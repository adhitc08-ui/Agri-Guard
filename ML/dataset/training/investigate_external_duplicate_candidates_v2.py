"""Add ORB/RANSAC, aligned SSIM and MobileNet feature checks to selected new-data pHash pairs."""
import csv,json,os,sys
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/"ML"/"dataset"/"processed"/"pretrain_v2"
sys.path.insert(0,str(ROOT/"ML"/"dataset"/"training"))
os.environ.setdefault("TORCH_HOME",str(ROOT/"ML"/".torch_cache"))
from investigate_duplicates_v2 import pair_evidence,embeddings
with (OUT/"external_candidate_inventory_v2.csv").open(encoding="utf-8-sig",newline="") as f: inv=list(csv.DictReader(f))
meta={r["image_path"].casefold():r for r in inv}
with (OUT/"external_vs_existing_duplicate_candidates_v2.csv").open(encoding="utf-8-sig",newline="") as f: cross=list(csv.DictReader(f))
internal_path=OUT/"external_internal_phash_candidates_v2.csv"
selected_sources={"cotton_sar_cld_2024","corn_leaf_disease_collection_2025","rice_false_smut_2020","rice_leaf_bacterial_fungal_2023","riceleafbd_2025","tari_zenodo_17085836"}
internal=[]
if internal_path.exists():
    with internal_path.open(encoding="utf-8-sig",newline="") as f:
        internal=[r for r in csv.DictReader(f) if r["candidate_dataset"] in selected_sources]
pairs=[]
for r in cross:
    a=meta.get(r["external_path"].casefold(),{})
    pairs.append({"scope":"BASE_VS_EXTERNAL","image_1":r["external_path"],"label_1":a.get("label",""),"source_1":r["external_dataset"],"image_2":r["base_path"],"label_2":r["base_label"],"source_2":r["base_source"],"phash_distance":int(r["phash_distance"]),"exact_sha256_match":r["exact_sha256_match"].casefold()=="true"})
for r in internal:
    a=meta.get(r["image_1"].casefold(),{});b=meta.get(r["image_2"].casefold(),{})
    pairs.append({"scope":"WITHIN_EXTERNAL_SOURCE","image_1":r["image_1"],"label_1":a.get("label",""),"source_1":r["candidate_dataset"],"image_2":r["image_2"],"label_2":b.get("label",""),"source_2":r["candidate_dataset"],"phash_distance":int(r["phash_distance"]),"exact_sha256_match":r["exact_sha256_match"].casefold()=="true"})
rgb_cache={};orb_cache={}; rows=[]
for i,r in enumerate(pairs,1):
    ev=pair_evidence(r["image_1"],r["image_2"],rgb_cache,orb_cache)
    rows.append({**r,**ev,"cross_label":r["label_1"]!=r["label_2"]})
    if i%250==0 or i==len(pairs):print(f"external geometry: {i}/{len(pairs)}",flush=True)
paths=sorted({p for r in pairs for p in (r["image_1"],r["image_2"])},key=str.casefold)
emb=embeddings(paths)
for i,r in enumerate(rows,1):
    r["embedding_cosine"]=float(np.dot(emb[r["image_1"]],emb[r["image_2"]]))
    high=(int(r["homography_inliers"])>=12 and float(r["inlier_ratio"])>=.50 and float(r["overlap_fraction"])>=.30 and float(r["aligned_ssim"])>=.84)
    related=(int(r["homography_inliers"])>=7 and float(r["inlier_ratio"])>=.30) or r["embedding_cosine"]>=.985
    if high:r["evidence_class"]="HIGH_CONFIDENCE_GEOMETRIC_PHOTO_RELATION"
    elif related:r["evidence_class"]="PROBABLE_RELATED_PHOTOGRAPHS"
    elif r["cross_label"] and (r["embedding_cosine"]>=.92 or int(r["homography_inliers"])>=4):r["evidence_class"]="UNRESOLVED_POSSIBLE_RELATION"
    elif r["embedding_cosine"]>=.90 or int(r["homography_inliers"])>=3:r["evidence_class"]="UNRESOLVED_POSSIBLE_RELATION"
    else:r["evidence_class"]="LOW_EVIDENCE_P_HASH_CANDIDATE"
    r["review_action"]=("Manual label/provenance review; keep together pending decision." if r["cross_label"] and r["evidence_class"]!="LOW_EVIDENCE_P_HASH_CANDIDATE" else "Do not count as independent until specimen/source grouping is checked." if r["evidence_class"]!="LOW_EVIDENCE_P_HASH_CANDIDATE" else "No additional pair review prioritized; pHash candidate alone is weak evidence.")
    if i%500==0 or i==len(rows):print(f"external embeddings: {i}/{len(rows)}",flush=True)
fields=list(rows[0]) if rows else ["scope","image_1","label_1","source_1","image_2","label_2","source_2","phash_distance","exact_sha256_match","cross_label","homography_inliers","inlier_ratio","overlap_fraction","aligned_ssim","embedding_cosine","evidence_class","review_action"]
with (OUT/"external_strong_duplicate_evidence_v2.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
queue=[r for r in rows if r["cross_label"] and r["evidence_class"]!="LOW_EVIDENCE_P_HASH_CANDIDATE"]
queue.sort(key=lambda r:(r["evidence_class"]!="HIGH_CONFIDENCE_GEOMETRIC_PHOTO_RELATION",-int(r["homography_inliers"]),-float(r["embedding_cosine"])))
with (OUT/"external_duplicate_human_review_queue_v2.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(queue)
status=Counter()
for r in rows:
    if r["scope"]=="BASE_VS_EXTERNAL":status[(r["image_1"].casefold(),"base")]=r["evidence_class"]
    else:status[(r["image_1"].casefold(),"internal")]=r["evidence_class"]
summary={"candidate_pairs_screened":len(rows),"base_vs_external_pairs":len(cross),"within_external_source_pairs_screened":len(internal),"high_confidence_geometric_pairs":sum(r["evidence_class"]=="HIGH_CONFIDENCE_GEOMETRIC_PHOTO_RELATION" for r in rows),"probable_related_pairs":sum(r["evidence_class"]=="PROBABLE_RELATED_PHOTOGRAPHS" for r in rows),"unresolved_pairs":sum(r["evidence_class"]=="UNRESOLVED_POSSIBLE_RELATION" for r in rows),"low_evidence_phash_pairs":sum(r["evidence_class"]=="LOW_EVIDENCE_P_HASH_CANDIDATE" for r in rows),"cross_label_human_review_pairs":len(queue),"decision_limit":"Automated similarity evidence only; no image removed or label corrected, and no similarity result proves plant/specimen independence."}
(OUT/"external_duplicate_summary_v2.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
print(json.dumps(summary,indent=2))
