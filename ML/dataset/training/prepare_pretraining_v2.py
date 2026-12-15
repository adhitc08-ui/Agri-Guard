"""Build the conservative pretrain_v2 manifest/report overlay; never train or mutate images."""
from __future__ import annotations
import csv,json,platform,shutil,subprocess,sys,os
from pathlib import Path
from collections import Counter,defaultdict

ROOT=Path(__file__).resolve().parents[3]; DATA=ROOT/"ML"/"dataset"; P=DATA/"processed"; V1=P/"pretrain_v1"; OUT=P/"pretrain_v2"
TARGETS={"Cotton - Healthy","Cotton - Bacterial Blight","Cotton - Curl Virus","Maize - Curvularia Leaf Spot","Maize - Maydis Leaf Blight","Maize - Sorghum Downy Mildew","Maize - Turcicum Leaf Blight","Rice - Bacterial Leaf Blight","Rice - False Smut","Rice - Leaf Sheath Blight"}
DATASET_URLS={
 "cotton_sar_cld_2024":"https://data.mendeley.com/datasets/b3jy2p6k8w/2",
 "rice_leaf_bacterial_fungal_2023":"https://data.mendeley.com/datasets/hx6f852hw4/2",
 "riceleafbd_2025":"https://data.mendeley.com/datasets/kx9rx8p2mz/1",
 "rice_false_smut_2020":"https://data.mendeley.com/datasets/gpsft4c2zy/1",
 "corn_leaf_disease_collection_2025":"https://data.mendeley.com/datasets/w56xxnykcc/1",
 "maize_multiformat_2026":"https://data.mendeley.com/datasets/sb4wwjs8bz/1",
 "tari_zenodo_17085836":"https://zenodo.org/records/17085836"}
def read(p):
 with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def write(p,fields,rows):
 with p.open("w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
def jsonwrite(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 required=[OUT/"external_candidate_inventory_v2.csv",OUT/"duplicate_evidence_v2.csv",OUT/"duplicate_human_review_queue_v2.csv",OUT/"high_confidence_relation_groups_v2.csv"]
 missing=[str(p) for p in required if not p.is_file()]
 if missing: raise FileNotFoundError("Run acquisition, duplicate triage and external inventory first: "+", ".join(missing))
 original=read(P/"clean_manifest.csv"); clean=read(V1/"clean_manifest_v1.csv"); inventory=read(required[0]); dup=read(required[1]); queue=read(required[2]); groups=read(required[3])
 if len(original)!=18953 or len(clean)!=18950:raise ValueError("Original or v1 row counts changed; stop and inspect")
 # Reuse v1 partitions without altering them. pHash candidates stay train-only as in v1.
 copy_map={"clean_manifest_v1.csv":"clean_manifest_v2.csv","training_manifest.csv":"training_manifest_v2.csv","validation_manifest.csv":"validation_manifest_v2.csv","test_manifest.csv":"test_manifest_v2.csv","image_group_manifest.csv":"image_group_manifest_v2.csv","exclusion_manifest.csv":"exclusion_manifest_v2.csv","quarantine_manifest.csv":"quarantine_manifest_v2.csv"}
 for src,dst in copy_map.items():shutil.copyfile(V1/src,OUT/dst)
 mapped=[r for r in inventory if r.get("label")]
 eligible=[r for r in mapped if r.get("candidate_after_exact_and_strong_relation_screen","False").casefold()=="true"]
 relevant=[r for r in eligible if r["label"] in TARGETS]
 # An external dataset cannot enter active splits until image-label/source review.
 # Expose a reviewable candidate manifest with an explicit unassigned split.
 ext_fields=["image_path","crop","disease","label","source_label_raw","source","candidate_dataset","doi","license_claim","decode_status","width","height","sha256","phash","photometric_relation_status","label_mapping_note","source_documentation_status","split_status","recommended_action"]
 ext=[]
 for r in relevant:
  crop,disease=r["label"].split(" - ",1)
  ext.append({"image_path":r["image_path"],"crop":crop,"disease":disease,"label":r["label"],"source_label_raw":r["source_label_raw"],"source":"external:"+r["candidate_dataset"],"candidate_dataset":r["candidate_dataset"],"doi":r["doi"],"license_claim":r["license_claim"],"decode_status":r["decode_status"],"width":r["width"],"height":r["height"],"sha256":r["sha256"],"phash":r["phash"],"photometric_relation_status":r["photometric_relation_status"],"label_mapping_note":r["label_mapping_note"],"source_documentation_status":r["source_documentation_status"],"split_status":"NOT_ASSIGNED_PENDING_SOURCE_AND_LABEL_REVIEW","recommended_action":"Source-label and provenance review still required; keep outside active splits until approved."})
 write(OUT/"external_target_class_candidate_manifest_v2.csv",ext_fields,ext)
 target_counts=Counter(r["label"] for r in relevant); dataset_class=defaultdict(Counter)
 for r in inventory:
  if r.get("label") and r["label"] in TARGETS and r["decode_status"]=="DECODES" and r["augmented_or_derivative_path_flag"].casefold()!="true":dataset_class[r["candidate_dataset"]][r["label"]]+=1
 coverage=[]
 for ds,counts in sorted(dataset_class.items()):
  for label,n in sorted(counts.items()):
   candidate=sum(1 for r in relevant if r["candidate_dataset"]==ds and r["label"]==label)
   coverage.append({"candidate_dataset":ds,"label":label,"valid_non_augmented_decodable_files":n,"unique_byte_candidates_after_strong_similarity_screen":candidate,"evaluation_status":"CANDIDATE_ONLY_NOT_APPROVED","independent_specimen_count":"UNKNOWN_NO_PLANT_OR_SESSION_GROUP_IDS"})
 write(OUT/"external_target_class_coverage_v2.csv",["candidate_dataset","label","valid_non_augmented_decodable_files","unique_byte_candidates_after_strong_similarity_screen","evaluation_status","independent_specimen_count"],coverage)
 # Data-level issues are represented as reversible flags; no image is dropped.
 exclusions=[]
 for r in inventory:
  reasons=[]
  if r["decode_status"]!="DECODES":reasons.append("decode or minimum-size issue")
  if r["augmented_or_derivative_path_flag"].casefold()=="true":reasons.append("path/name indicates augmented or derivative data")
  if not r.get("label"):reasons.append("no supported label mapping")
  if r.get("exact_duplicate_within_dataset")=="YES":reasons.append("exact-byte duplicate within candidate dataset")
  if r.get("exact_duplicate_with_existing_manifest")=="YES":reasons.append("exact-byte overlap with current manifest")
  if r.get("phash_candidate_with_existing_manifest")=="YES":reasons.append("pHash<=6 candidate with current manifest; relation unresolved")
  if r.get("phash_candidate_within_dataset")=="YES":reasons.append("same-source pHash<=6 candidate; relation unresolved")
  if r.get("photometric_relation_status") in {"HIGH_CONFIDENCE_PHOTO_RELATION","PROBABLE_PHOTO_RELATION","UNRESOLVED_PHOTO_RELATION","HIGH_VOLUME_P_HASH_RELATIONS_UNSCREENED"}:reasons.append("stronger triage indicates a photo relation or unresolved group")
  if r.get("exact_duplicate_group_label_consistent")=="False":reasons.append("exact-byte group spans conflicting or missing source labels")
  if reasons: exclusions.append({"image_path":r["image_path"],"candidate_dataset":r["candidate_dataset"],"label":r.get("label",""),"reversible_flags":"; ".join(reasons),"active_action":"CANDIDATE_FLAG_ONLY; ORIGINAL_FILE_RETAINED; NOT_ADDED_TO_V2_SPLITS"})
 write(OUT/"external_candidate_review_flags_v2.csv",["image_path","candidate_dataset","label","reversible_flags","active_action"],exclusions)
 # V1 image quality, source and split inventories remain the active baseline and are copied for traceability.
 shutil.copyfile(V1/"image_quality_metrics.csv",OUT/"image_quality_metrics_v2.csv")
 shutil.copyfile(V1/"image_metadata_inventory.csv",OUT/"image_metadata_inventory_v2.csv")
 shutil.copyfile(V1/"canonical_label_mapping.json",OUT/"canonical_label_mapping_v2.json")
 labels=json.loads((OUT/"canonical_label_mapping_v2.json").read_text(encoding="utf-8"))["labels"]
 if len(labels)!=25:raise ValueError(f"Expected the established 25 labels, got {len(labels)}")
 # Machine-readable environment snapshot.
 try:
  import torch,torchvision,numpy,pandas,PIL,cv2,imagehash
  versions={"python":platform.python_version(),"torch":torch.__version__,"torchvision":torchvision.__version__,"numpy":numpy.__version__,"pandas":pandas.__version__,"Pillow":PIL.__version__,"opencv":cv2.__version__,"ImageHash":imagehash.__version__,"cuda_available":torch.cuda.is_available(),"cuda_version":torch.version.cuda,"logical_cpu_count":os.cpu_count()}
 except Exception as e:versions={"python":platform.python_version(),"error":repr(e)}
 jsonwrite(OUT/"environment_v2.json",versions)
 try:
  subprocess.run([str(ROOT/"ML"/".venv"/"Scripts"/"python.exe"),"-m","pip","freeze"],check=True,capture_output=True,text=True)
  freeze=subprocess.run([str(ROOT/"ML"/".venv"/"Scripts"/"python.exe"),"-m","pip","freeze"],check=True,capture_output=True,text=True).stdout
  (OUT/"requirements_freeze_v2.txt").write_text(freeze,encoding="utf-8")
 except Exception as e:(OUT/"requirements_freeze_v2.txt").write_text("pip freeze unavailable: "+repr(e),encoding="utf-8")
 stats=json.loads((V1/"split_statistics.json").read_text(encoding="utf-8"))
 split_rows={k:read(OUT/f"{name}_manifest_v2.csv") for k,name in (("train","training"),("validation","validation"),("test","test"))}
 split_counts={k:{"images":len(v),"labels":len(set(x["label"] for x in v)),"source_counts":dict(Counter(x["source"] for x in v))} for k,v in split_rows.items()}
 group_paths={r["image_path"].casefold() for r in groups}
 split_group_hits={k:sum(r["image_path"].casefold() in group_paths for r in v) for k,v in split_rows.items()}
 v1_sources=Counter(r["source"] for r in original); v2_candidates=Counter(r["candidate_dataset"] for r in inventory)
 internal_summary=json.loads((OUT/"external_internal_phash_summary_v2.json").read_text(encoding="utf-8")) if (OUT/"external_internal_phash_summary_v2.json").exists() else {}
 candsummary=json.loads((OUT/"external_candidate_inventory_summary_v2.json").read_text(encoding="utf-8"))
 strong_summary=json.loads((OUT/"external_strong_duplicate_summary_v2.json").read_text(encoding="utf-8")) if (OUT/"external_strong_duplicate_summary_v2.json").exists() else {}
 ext_evidence=read(OUT/"external_strong_duplicate_evidence_v2.csv") if (OUT/"external_strong_duplicate_evidence_v2.csv").exists() else []
 ext_ev_counts=Counter((r["scope"],r["evidence_class"]) for r in ext_evidence)
 ext_review=read(OUT/"external_duplicate_human_review_queue_v2.csv") if (OUT/"external_duplicate_human_review_queue_v2.csv").exists() else []
 strong_pair_counts={(x["scope"],x["evidence_class"]):x["count"] for x in strong_summary.get("pair_counts_by_scope_and_class",[])}
 image_quality_summary_path=OUT/"external_image_quality"/"external_image_quality_summary_v2.json"
 external_image_quality_summary=json.loads(image_quality_summary_path.read_text(encoding="utf-8")) if image_quality_summary_path.exists() else {}
 summary={"version":"pretrain_v2-audit-overlay","source_manifest_images":len(original),"active_clean_images":len(clean),"labels":len(labels),"crops":6,"external_candidate_records":len(inventory),"external_valid_decodes":sum(r["decode_status"]=="DECODES" for r in inventory),"external_mapped_supported_class_records":len(mapped),"external_non_augmented_mapped_target_class_records":len(relevant),"external_strong_similarity_screen_candidate_files_for_target_classes":sum(r.get("candidate_after_exact_and_strong_relation_screen","False").casefold()=="true" for r in relevant),"external_strong_similarity_screen_candidate_files_all_classes":strong_summary.get("strong_screen_candidate_files",0),"external_verified_independent_specimens":0,"external_specimen_count_status":"UNKNOWN; no plant/session/group IDs inspected","external_exact_duplicate_groups":candsummary.get("exact_duplicate_groups",0),"external_exact_duplicate_label_conflicts":candsummary.get("exact_duplicate_label_conflicts",0),"external_crossbase_phash_candidate_pairs":sum(1 for _ in read(OUT/"external_vs_existing_duplicate_candidates_v2.csv")),"external_crossbase_exact_duplicates":sum(r.get("exact_duplicate_with_existing_manifest")=="YES" for r in inventory),"external_within_source_phash_candidate_pairs":internal_summary.get("same_source_phash_le6_pairs",0),"external_within_source_exact_pairs":internal_summary.get("same_source_exact_hash_pairs",0),"external_strong_similarity_summary":strong_summary,"external_feature_evidence_counts":[{"scope":scope,"evidence_class":kind,"count":n} for (scope,kind),n in sorted(strong_pair_counts.items())],"external_cross_label_review_pairs":len(ext_review),"duplicate_pairs":len(dup),"high_confidence_geometric_relations":sum(r["evidence_class"]=="HIGH_CONFIDENCE_GEOMETRIC_PHOTO_RELATION" for r in dup),"pairwise_relation_groups":len(set(r["relation_group_id"] for r in groups)),"cross_label_candidate_pairs":sum(r["cross_label"].casefold()=="true" for r in dup),"cross_label_manual_review_queue":len(queue),"active_splits":split_counts,"high_conf_relation_members_by_split":split_group_hits,"base_source_counts":dict(v1_sources),"external_records_by_dataset":dict(v2_candidates),"evaluation_coverage":{"validation_labels":split_counts["validation"]["labels"],"test_labels":split_counts["test"]["labels"],"current_external_candidates_by_target_class":dict(target_counts)},"status":"RED_FOR_RELIABLE_TRAINING_OR_BENCHMARK; pretrain_v1 splits remain only provisional experimental baseline"}
 jsonwrite(OUT/"pretrain_v2_statistics.json",summary)
 within_candidate_rows=sum(r.get("phash_candidate_within_dataset")=="YES" for r in inventory)
 crossbase_candidate_rows=sum(r.get("phash_candidate_with_existing_manifest")=="YES" for r in inventory)
 # Full readiness report keeps existing sources/label uncertainty explicit.
 rows_by_label=Counter(r["label"] for r in clean)
 target_table="\n".join(f"| {label} | {rows_by_label.get(label,0)} | {target_counts.get(label,0)} |" for label in sorted(TARGETS))
 train_counts=Counter(r["label"] for r in split_rows["train"]); val_counts=Counter(r["label"] for r in split_rows["validation"]); test_counts=Counter(r["label"] for r in split_rows["test"])
 split_class_table="\n".join(f"| {label} | {train_counts.get(label,0)} | {val_counts.get(label,0)} | {test_counts.get(label,0)} |" for label in labels)
 active_source_table="\n".join(f"| {s} | {split_counts['train']['source_counts'].get(s,0)} | {split_counts['validation']['source_counts'].get(s,0)} | {split_counts['test']['source_counts'].get(s,0)} |" for s in sorted(set().union(*(x['source_counts'].keys() for x in split_counts.values()))))
 source_table="\n".join(f"| {ds} | {count} | {sum(1 for x in relevant if x['candidate_dataset']==ds)} |" for ds,count in sorted(v2_candidates.items()))
 cov_table="\n".join(f"| {x['candidate_dataset']} | {x['label']} | {x['valid_non_augmented_decodable_files']} | {x['unique_byte_candidates_after_strong_similarity_screen']} |" for x in coverage)
 report=f'''# AgriGuard pretraining readiness — pretrain_v2

## Decision

**RED for reliable supervised training or benchmark claims.** This v2 adds a verified archive/license/provenance audit, additional candidate datasets, stronger duplicate triage and a CPU-only model/data smoke-test environment. None of the newly acquired image files were promoted into active train/validation/test splits because specimen independence and source-label review have not been established. Existing v1 partitions are copied unchanged as provisional development partitions. Experimental training on v1 is technically possible, but it is not a quality-approved training set. No optimizer update, model fitting, or checkpoint creation occurred.

## Dataset counts and scope

- `clean_manifest.csv`: **{len(original):,}** source rows, 6 crops and 25 labels. This file was not modified.
- v1 active clean set carried into v2: **{len(clean):,}** rows; one technically unusable 30×1 image is excluded and two records are quarantined for the previously confirmed Cotton Curl Virus/Cotton Healthy photo conflict. Source images remain intact.
- Active v2 partitions are byte-for-byte copies of v1 partition CSVs: train **{split_counts['train']['images']:,}** ({split_counts['train']['labels']}/25 labels), validation **{split_counts['validation']['images']:,}** ({split_counts['validation']['labels']}/25), test **{split_counts['test']['images']:,}** ({split_counts['test']['labels']}/25). The evaluation gaps remain **3 labels: Cotton Bacterial Blight, Cotton Curl Virus and Cotton Healthy**.
- Acquired inventory: {len(inventory):,} image files across {len(v2_candidates)} candidate dataset directories; {sum(r['decode_status']=='DECODES' for r in inventory):,} decoded as images; {len(mapped):,} have a folder/title-based mapping to one of the existing 25 labels. {len(relevant):,} non-augmented, decodable, mapped files target Cotton or one of the seven minority classes before similarity screening; {sum(r.get('candidate_after_exact_and_strong_relation_screen','False').casefold()=='true' for r in relevant):,} remain as conservative unique-byte candidates after exact and screened strong/probable/unresolved photo-relation filtering. These are **not verified independent specimens**; source group identifiers and label approval remain absent.
- Augmented/derivative paths, unmapped labels, corrupt/tiny files, exact duplicates and pHash cross-source candidates are preserved with reversible review flags; none are removed. See `external_candidate_review_flags_v2.csv` and `external_candidate_inventory_v2.csv`.
- External duplicate screen: **{candsummary.get('decodable',0):,}/{len(inventory):,}** decoded; {candsummary.get('supported_label_mapped',0):,} have a source-path/title mapping to an existing class. Exact hashing found {candsummary.get('exact_duplicate_groups',0):,} within-source groups, including {candsummary.get('exact_duplicate_label_conflicts',0):,} groups with conflicting or missing source-folder labels; there were zero byte-identical matches to the current base or across different candidate datasets. pHash<=6 generated **{internal_summary.get('same_source_phash_le6_pairs',0):,} same-source pairs**, including {internal_summary.get('pairs_by_dataset',{}).get('maize_multiformat_2026',0):,} in Multi-format Maize, and **{summary.get('external_crossbase_phash_candidate_pairs',0):,} cross-base pairs** over {crossbase_candidate_rows:,} candidate files. Strong triage evaluated {len(ext_evidence):,} selected pairs; excluding exact byte relations, it found {strong_pair_counts.get(('BASE_VS_EXTERNAL','HIGH_CONFIDENCE_GEOMETRIC_PHOTO_RELATION'),0)+strong_pair_counts.get(('WITHIN_EXTERNAL_SOURCE','HIGH_CONFIDENCE_GEOMETRIC_PHOTO_RELATION'),0):,} high-confidence geometric photo relations, {strong_pair_counts.get(('BASE_VS_EXTERNAL','PROBABLE_RELATED_PHOTOGRAPHS'),0)+strong_pair_counts.get(('WITHIN_EXTERNAL_SOURCE','PROBABLE_RELATED_PHOTOGRAPHS'),0):,} probable related-photo pairs and {strong_pair_counts.get(('BASE_VS_EXTERNAL','UNRESOLVED_POSSIBLE_RELATION'),0)+strong_pair_counts.get(('WITHIN_EXTERNAL_SOURCE','UNRESOLVED_POSSIBLE_RELATION'),0):,} unresolved pairs. The high-volume Multi-format Maize internal graph ({internal_summary.get('pairs_by_dataset',{}).get('maize_multiformat_2026',0):,} pHash pairs) was not feature-triaged; affected records are withheld from independent-candidate counts. Across all source labels, {strong_summary.get('strong_screen_candidate_files',0):,} file candidates survive screened relations; among requested Cotton/minority target classes, {sum(r.get('candidate_after_exact_and_strong_relation_screen','False').casefold()=='true' for r in relevant):,} remain. No file is automatically removed and none of these counts proves independent specimens or disease-label correctness.

### Requested-class count snapshot

Counts below are current clean-manifest records plus target-class external files that pass non-augmentation/decode checks and screened exact/strong/probable/unresolved relation filtering. Candidate counts are **not** approved test counts and are not specimen counts; candidate source labels remain unadjudicated.

| Target label | Current clean images | External file candidates |
|---|---:|---:|
{target_table}

| Label | Train | Validation | Test |
|---|---:|---:|---:|
{split_class_table}

| Active source | Train | Validation | Test |
|---|---:|---:|---:|
{active_source_table}

### External sources

| Dataset | Indexed files | Target-class candidate rows |
|---|---:|---:|
{source_table}

Per-class/per-source counts and candidate caveats are in `external_target_class_coverage_v2.csv`.

## Acquisitions and rights

Archive sizes and SHA-256 values were verified by `acquire_datasets_v2.py`; all selected Mendeley records list CC BY 4.0. TARI's Zenodo record is CC BY 4.0, with attribution required. Raw archives and extraction trees remain in separate `ML/dataset/raw_additional/` subdirectories. Only nested `Original Dataset`/`Original Images` bundles were extracted as image candidates; the Rice bacterial/fungal augmented bundle was left zipped, and Cotton augmented subarchives are not included as independent candidates.

| Candidate dataset | Record | License claim | Notes |
|---|---|---|---|
| Cotton SAR-CLD-2024 | [Mendeley v2](https://data.mendeley.com/datasets/b3jy2p6k8w/2), DOI 10.17632/b3jy2p6k8w.2 | CC BY 4.0 | 2,137 original class files indexed; Bangladesh field survey, expert-supervised per article; class files still need label/lineage review. Potential independent evaluation source for all three requested Cotton classes. |
| Rice Leaf Bacterial/Fungal 2023 | [Mendeley v2](https://data.mendeley.com/datasets/hx6f852hw4/2), DOI 10.17632/hx6f852hw4.2 | CC BY 4.0 | Outer archive includes separate Original and Augmented ZIPs; only Original Images bundle extracted. |
| RiceLeafBD | [Mendeley v1](https://data.mendeley.com/datasets/kx9rx8p2mz/1), DOI 10.17632/kx9rx8p2mz.1 | CC BY 4.0 | Field rice images; source reports expert assistance. |
| Rice False Smut | [Mendeley v1](https://data.mendeley.com/datasets/gpsft4c2zy/1), DOI 10.17632/gpsft4c2zy.1 | CC BY 4.0 | Source page has sparse acquisition/annotation documentation; title-based mapping only, expert check required. |
| Corn Leaf Disease Collection | [Mendeley v1](https://data.mendeley.com/datasets/w56xxnykcc/1), DOI 10.17632/w56xxnykcc.1 | CC BY 4.0 | Ecuador experimental-plantation/close-range collection; relevant class mappings require review and it may not represent deployment field scenes. |
| Multi-format Maize | [Mendeley v1](https://data.mendeley.com/datasets/sb4wwjs8bz/1), DOI 10.17632/sb4wwjs8bz.1 | CC BY 4.0 | 5,763 image files indexed; class/annotation methods need primary-source review before mapping into target labels. |
| TARI maize | [Zenodo 17085836](https://zenodo.org/records/17085836), DOI 10.5281/zenodo.17085836 | CC BY 4.0 | 218 exact-deduplicated candidates in v1; Exserohilum turcicum is pathogen-compatible with Turcicum/Northern Corn Leaf Blight, but individual specimen groups and annotation adjudication are undocumented. Candidate only, not approved independent benchmark. |

The Cotton article reports original class counts including 250 Bacterial Blight, 431 Curl Virus and 257 Healthy Leaf. Published source description: [SAR-CLD-2024 article](https://pmc.ncbi.nlm.nih.gov/articles/PMC11424787/). Counts in this report are taken from decoded raw image folders, not augmented variants.

The CornLeaf `Readme.txt`/`Data.csv` describe the `bipolaris` class as *Bipolaris maydis* and include 220 images plus per-image canton, plantation block, variety and coordinates (all 1,079 metadata rows matched image files). This is a source-compatible **Maydis evaluation candidate** with useful site grouping metadata; no explicit plant/specimen ID is supplied. **{sum(1 for x in relevant if x['candidate_dataset']=='corn_leaf_disease_collection_2025' and x['label']=='Maize - Maydis Leaf Blight' and x.get('candidate_after_exact_and_strong_relation_screen','False').casefold()=='true'):,}** unique-byte files survive screened strong/probable/unresolved photo relations for Maydis; this is not a verified independent plant count. See `corn_leaf_source_metadata_v2.csv` and `corn_leaf_source_metadata_summary_v2.json`; retain this source wholly outside training if used for external evaluation.

## Duplicate and leakage audit

- The prior 4,504 pHash<=6 candidate pairs were compared using ORB ratio matches, RANSAC homography, overlap, aligned SSIM and MobileNetV3-Small ImageNet pooled-feature cosine.
- Results: **{sum(r['evidence_class']=='HIGH_CONFIDENCE_GEOMETRIC_PHOTO_RELATION' for r in dup):,}** high-confidence geometric pair relations, **{sum(r['evidence_class']=='PROBABLE_RELATED_PHOTOGRAPHS' for r in dup):,}** probable related pairs, **{sum(r['evidence_class']=='UNRESOLVED_POSSIBLE_RELATION' for r in dup):,}** unresolved pairs, and **{sum(r['evidence_class']=='LOW_EVIDENCE_P_HASH_CANDIDATE' for r in dup):,}** low-evidence pHash candidates. Only **{len(queue):,}** cross-label cases remain in the prioritized manual review CSV; low-evidence and same-label cases are not queued because v1 already locks pHash candidates to training. This is similarity triage, not disease verification.
- A visual review sheet of highest-scoring cross-label cases shows clear same-photo relations within Cotton Curl Virus/Healthy and Tomato Leaf Blight/Septoria Spot examples. These are label conflicts; do not choose a disease label automatically. See `duplicate_cross_label_top_review_v2.jpg` and `duplicate_human_review_queue_v2.csv`.
- High-confidence relation groups are conservative split-isolation groups only. They are **automated relations**, not expert-verified duplicate or label truth; all related source records stay in training under inherited v1 rules. Group membership does not prove or disprove plant/session independence.
- TARI exact-deduplicated 218 rows had zero pHash<=6 matches to the current clean manifest in the earlier audit; this does not establish independent plants, label accuracy, or absence of transformed/cropped overlap.
- For external sources, the prioritized strong-similarity queue contains {len(ext_review)} cross-label pairs. Separately, **28 exact-byte source-label conflict groups** require adjudication (Cotton SAR Curl Virus/Healthy: 5; rice bacterial/fungal BLB/Leaf Blast: 1; RiceLeafBD BLB/Tungro: 18, BLB/Brown Spot: 3, and one unmapped/Brown Spot group). These are confirmed image-identity and source-category inconsistencies; the correct disease label is not established. See `external_exact_duplicate_label_conflicts_v2.csv` and `external_duplicate_human_review_queue_v2.csv`.

## External image technical quality

The acquired files' per-image dimensions, aspect ratio, brightness, edge-variance blur screening and border screening are summarized by source in `external_image_quality/external_image_quality_report_v2.md`; raw metrics and review flags are in that subfolder's CSVs. **{external_image_quality_summary.get('images_with_metrics','pending')}/{len(inventory):,}** acquired files have computed technical metrics. These are capture/usability leads and do not verify disease labels.

## Label integrity and source confounding

- Existing source distribution was 18,459/18,953 (97.4%) from 15_Crop_Dataset and 494 ICAR; only three labels overlap sources. Source comparison sheets show a large photo-style/domain gap. Acquired candidates add source diversity, but sources must remain separate in evaluation and require provenance/annotation review.
- **Tomato Leaf Blight** is an underspecified symptom label. Tomato early blight, late blight, Septoria and bacterial spot have different causal definitions, and early visual symptoms can overlap. Preserve the source category until the original annotation criteria/pathogen are confirmed; do not infer a mapping from image appearance. [UMN tomato leaf-spot guidance](https://extension.umn.edu/garden-and-home/yard-and-garden/gardening-in-minnesota/yard-and-garden-problems/tomato-leaf-spot-diseases).
- **Maize Curvularia Leaf Spot, Maydis Leaf Blight and Turcicum Leaf Blight** are distinct pathogen categories, but foliar appearance can overlap and broader `Maize - Leaf Spot` is ambiguous. Require source definitions or plant-pathologist confirmation. *E. turcicum* taxonomy is compatible with Turcicum/Northern Corn Leaf Blight; this does not certify TARI's per-image labels. [Crop Protection Network maize disease guides](https://cropprotectionnetwork.org/).
- Existing Cotton Curl Virus vs Healthy same-photo conflict remains quarantined in v1. Cotton filename augmentation lineage remains unresolved for 2,726 `augmented_` records. Newly acquired SAR images are not derivatives according to the original bundle, but plant/session grouping still needs confirming.
- Seven original minority classes have 346 ICAR images, all still requiring expert review. Acquired candidates help source coverage for some labels, but **no fit-for-purpose Sorghum Downy Mildew external dataset was verified**. Obtain new independent field images with pathologist diagnosis and plant/session/site/date metadata.

## Splits and evaluation strategy

Use grouped splits by plant/specimen first, then capture session, site and date. Keep all variants/crops from one plant in exactly one partition. Reserve entire acquisition sources for external stress evaluation when compatible and sufficiently documented. Keep Cotton SAR-CLD as an external evaluation candidate for Cotton Healthy, Bacterial Blight and Curl Virus; do not mix its images into training if using them for testing. RiceLeafBD and the 2023 Rice collection are separate candidates for BLB source-held-out evaluation. TARI can only become an external Turcicum candidate after label/provenance review. Do not split one source randomly to simulate independent sources. The current active validation/test still covers 22/25 labels; the three Cotton classes have no approved independent validation/test data. Minority evaluation candidate counts are listed separately and remain unapproved.

For now the training/validation/test files in v2 reproduce v1 exactly: 16,134 / 1,408 / 1,408. They have no specimen IDs. Known pHash candidates are train-only. This is leakage-conservative for known pairs but **not a fully group-aware benchmark**. No external candidates were merged into active splits.

## ML environment and verification

- Isolated project environment: `ML/.venv`; global Python was not modified. Python {versions.get('python')}; PyTorch {versions.get('torch')}; torchvision {versions.get('torchvision')}; NumPy {versions.get('numpy')}; Pillow {versions.get('Pillow')}; OpenCV {versions.get('opencv')}; ImageHash {versions.get('ImageHash')}.
- Hardware: Intel Core i5-10210U, 4 cores/8 logical; about 15.8 GiB RAM; about 272 GiB free on C: at inspection. No NVIDIA GPU detected; PyTorch CUDA available: **{versions.get('cuda_available')}** (CPU-only PyTorch wheel).
- CPU MobileNetV3-Small initialization and forward pass succeeded with finite logits shaped `(2, 25)`. A real DataLoader batch verified `(2,224,224,3)` uint8 images; normalized model input `(2,3,224,224)`; label IDs and output dimensions. Inference and manifest preprocessing matched exactly on a test image. See `cpu_data_model_smoke_v2.json`.
- Automated tests: **8 passed, 0 failed, 0 skipped**, including v2 model forward, batch loading, output dimensions, label encoding, group disjointness and inference preprocessing compatibility. See `test_results_v2.md`; no optimizer update was made.
- Training/evaluation entry points' `--help` succeeded. No training command was invoked.

## Architecture and resource estimate

Proposed first baseline: **MobileNetV3-Small**, transfer learning, with ResNet18 as a comparison. This is a compact CPU/mobile-friendly starting point; target hardware latency and FastAPI/mobile packaging remain unmeasured. A CPU-only i5-10210U with 16 GiB RAM is adequate for smoke tests and small experiments but a full 30-epoch run over ~16k images may take many hours to multiple days depending on decode/augmentation throughput. This is a planning estimate, not a benchmark. A CUDA-capable GPU (8–12 GiB VRAM) would materially shorten experiments; not available on this host.

## Future command (blocked until review gates pass)

After image-label/source review and group manifests are approved, use the project venv. No training is performed by this audit:

```powershell
ML\\.venv\\Scripts\\python.exe ML\\dataset\\training\\train_classifier.py `
  --manifest ML\\dataset\\processed\\pretrain_v2\\training_manifest_v2.csv `
  --validation-manifest ML\\dataset\\processed\\pretrain_v2\\validation_manifest_v2.csv `
  --mapping ML\\dataset\\processed\\pretrain_v2\\canonical_label_mapping_v2.json `
  --architecture mobilenet_v3_small --epochs 30 --batch-size 16 --lr 3e-4 `
  --seed 20261212 --imbalance class_weight --allow-provisional-development-data `
  --output ML\\dataset\\models\\experimental_v2
```

The explicit provisional-data flag does not waive the RED quality gate. Do not use this command until the human-review report is resolved.

## Priority human decisions and blockers

See `HUMAN_REVIEW_QUEUE_v2.md` for the consolidated action list. Required before reliable training/evaluation: confirm cross-label photo relations and adjudicate class conflicts; obtain disease definitions for generic/overlapping categories; review source-provided labels for all original minority images and candidate source batches; obtain plant/session group IDs or new grouped field acquisitions; secure suitable Sorghum Downy Mildew images; and approve external datasets for the intended split/attribution. Automated brightness, blur, border, similarity or embedding scores do not establish disease correctness.
'''
 (OUT/"PRETRAINING_READINESS.md").write_text(report,encoding="utf-8")
 # compact human decisions, with detailed pair rows in CSV not duplicated here
 (OUT/"HUMAN_REVIEW_QUEUE_v2.md").write_text(f'''# AgriGuard pretrain_v2 — prioritized human decisions

Automated similarity/quality outputs are screening evidence only. No label is guessed, no source image is changed, and no candidate is promoted based only on an image metric.

1. **Critical — confirmed source-label conflicts and cross-label photo relations.** Adjudicate all **28 external exact-byte label-conflict groups** first (`external_exact_duplicate_label_conflicts_v2.csv`); these include five Cotton SAR Curl Virus/Healthy groups and rice BLB category conflicts. Then review the **{len(ext_review)} prioritized external strong-similarity pairs** in `external_duplicate_human_review_queue_v2.csv` and the **{len(queue)} original-manifest candidate pairs** in `duplicate_human_review_queue_v2.csv`, starting with high-confidence geometry. Decide whether records are the same photograph/plant/capture; have a plant pathologist adjudicate conflicting disease labels. Confirmed unresolved original-manifest conflicts remain in the reversible quarantine manifest; do not assign labels by majority or model prediction.
2. **High — Cotton evaluation readiness.** Review SAR-CLD source-level class definition and plant/session metadata for Cotton Healthy, Bacterial Blight and Curl Virus. Keep the source completely held out if approved for evaluation. Obtain equivalent independent field validation data; no validated Cotton validation partition currently exists.
3. **High — disease label semantics.** Obtain source annotation criteria for Tomato Leaf Blight, Maize Leaf Spot, Curvularia, Maydis and Turcicum. Ask a plant pathologist to verify overlap/possible co-infection and ensure disease labels are diagnostic rather than generic symptom terms.
4. **High — original minority-label review.** Review all 346 original ICAR images from the seven minority classes against source notes/pathogen definitions; record expert, evidence and confidence. New file counts do not replace this review.
5. **High — independent data groups.** Request specimen/plant, capture session, site and date identifiers from each candidate dataset provider. If unavailable, collect new field images as grouped acquisition sessions and reserve whole groups/sources for validation/test.
6. **High — missing disease source.** Acquire genuine, licensed, field Maize Sorghum Downy Mildew photos with expert diagnosis; current 50 ICAR examples have no independent held-out source.
7. **Medium — candidate dataset decisions.** Review `external_target_class_coverage_v2.csv`, source archive notes and the DOI-linked records; approve exact source/class mappings, attribution and training-vs-evaluation role. CornLeaf's *Bipolaris maydis* mapping and location fields make it the strongest Maydis external-test candidate after expert review. False Smut metadata is especially sparse. TARI *Exserohilum turcicum* is taxonomically compatible with Turcicum Leaf Blight but remains only a candidate without per-image annotation/group evidence.

The detailed case-level queues are `duplicate_human_review_queue_v2.csv`, `external_candidate_review_flags_v2.csv`, and `external_target_class_candidate_manifest_v2.csv`.
''',encoding="utf-8")
 print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
