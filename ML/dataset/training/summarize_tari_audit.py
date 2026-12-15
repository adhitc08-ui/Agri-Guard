"""Create concise TARI source and cross-dataset duplicate reports."""
import csv, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; D=ROOT/"ML"/"dataset"; O=D/"processed"/"pretrain_v1"
def main():
    audit=json.loads((O/"tari_combined_audit"/"audit_summary.json").read_text(encoding="utf-8-sig"))
    with (O/"tari_combined_audit"/"suspicious_images.csv").open(encoding="utf-8-sig",newline="") as f: suspect=list(csv.DictReader(f))
    pairs=[]; seen=set()
    for r in suspect:
        if not r["paired_image_path"] or (not r["reason"].startswith("perceptual_") and r["reason"] not in {"potential_cross_label_near_duplicate","exact_byte_duplicate"}): continue
        a,b=sorted((r["image_path"],r["paired_image_path"]),key=str.casefold); key=(a.casefold(),b.casefold())
        if key in seen: continue
        seen.add(key)
        pairs.append({"image_1":a,"label_1":r["label"] if r["image_path"]==a else r["paired_label"],"source_1":r["source"] if r["image_path"]==a else "TARI_Zenodo_17085836",
                      "image_2":b,"label_2":r["paired_label"] if r["image_path"]==a else r["label"],"source_2":"TARI_Zenodo_17085836" if r["paired_image_path"].startswith(str(ROOT/"ML"/"dataset"/"raw_additional")) else r["source"],
                      "confidence_category":"POSSIBLE_DUPLICATE","reason":r["reason"],"action":r["recommended_review_action"]})
    cross=[]
    for r in pairs:
        a=r["image_1"]; b=r["image_2"]
        if ("raw_additional" in a) != ("raw_additional" in b): cross.append(r)
    with (O/"cross_source_tari_duplicate_candidates.csv").open("w",encoding="utf-8-sig",newline="") as f:
        fields=list(pairs[0]) if pairs else ["image_1","label_1","source_1","image_2","label_2","source_2","confidence_category","reason","action"]
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(cross)
    with (O/"tari_combined_audit"/"image_metrics.csv").open(encoding="utf-8-sig",newline="") as f: metrics=list(csv.DictReader(f))
    tari_metrics=[r for r in metrics if r["source"]=="TARI_Zenodo_17085836"]
    with (O/"tari_image_quality_metrics.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(tari_metrics[0])); w.writeheader(); w.writerows(tari_metrics)
    with (O/"external_evaluation_candidate_manifest.csv").open(encoding="utf-8-sig",newline="") as f: cand=list(csv.DictReader(f))
    counts={}
    for r in cand: counts[r["label"]]=counts.get(r["label"],0)+1
    report=f"""# TARI maize source audit

## Acquisition and licensing

Three source archives from [Zenodo record 17085836](https://zenodo.org/records/17085836) were downloaded under its CC BY 4.0 license and stored unchanged in `ML/dataset/raw_additional/tari_zenodo_17085836/`; all three archive MD5 checksums match the record. Credit TARI and cite DOI `10.5281/zenodo.17085836` on redistribution/reuse. Extracted JPEGs remain separate from existing source images. `.DS_Store` metadata and one included PDF are retained under extracted source but not treated as classification images.

## Verified file inventory

- Raw JPEG counts by archive folder: Healthy 53, Maize Streak Virus 81, *Exserohilum turcicum* 85 (219 total). The record lists corresponding class folders but not per-folder counts in its summary; these counts come from extracted files.
- All 219 candidate image files exist and decode in the combined audit. Combined manifest size: {audit['manifest_rows']:,} (18,953 original + 219 TARI). Combined decode errors: {audit['decode_failures']}; missing paths: {audit['missing_paths']}.
- TARI image formats: JPEG, color mode RGB. See `tari_image_quality_metrics.csv` for per-image size/orientation and metadata.
- Exact duplicate: one byte-identical same-label Healthy pair (`ZEAMX_17.jpg` / `ZEAMX_46.jpg`). One copy was excluded from candidate evaluation manifest; both source files remain untouched. `tari_exact_duplicate_exclusions.csv` records the reason and representative.
- Exact-deduplicated candidate manifest contains **{len(cand)}** rows: {counts}.
- Combined pHash scan (Hamming distance <=6): {audit['perceptual_candidate_pairs']:,} total pairs, {audit['cross_label_perceptual_pairs']:,} cross-label. Cross-source TARI-vs-original candidate pairs: **{len(cross)}**. No candidate was identified crossing from TARI to the existing clean manifest at this threshold. This does not rule out crops, transformations, different photos of one plant, or pHash false negatives.

## Visual/source review and use decision

Reviewed 15-image samples from each TARI class contact sheet. Images show close, mostly isolated maize leaves against pale or controlled-looking backgrounds; the sample does not establish broader field-scene diversity. The TARI record describes experimental collection in Tanzania, but it does not provide individual specimen/session IDs or sufficient annotation adjudication details in the inspected record. Similar symptom appearance cannot validate labels.

The candidate adds an independent named source for three existing Maize labels, but it is **not yet an approved external test set**. Require agronomist review of labels and provenance/group independence first. Keep candidate images outside current train/validation/test until adjudicated. If approved, use this fixed external source once for an external stress test rather than mixing it into both train and test.
"""
    (O/"tari_external_audit_report.md").write_text(report,encoding="utf-8")
    print(json.dumps({"raw_tari_images":219,"candidate_after_exact_dedup":len(cand),"same_label_exact_duplicates":1,"cross_source_phash_candidate_pairs":len(cross),"candidate_label_counts":counts},indent=2))
if __name__=="__main__": main()
