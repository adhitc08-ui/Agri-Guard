"""Index the three licensed TARI Zenodo maize classes without merging them."""
import argparse, csv, hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
SOURCE=ROOT/"ML"/"dataset"/"raw_additional"/"tari_zenodo_17085836"/"extracted"
BASE=ROOT/"ML"/"dataset"/"raw_additional"/"tari_zenodo_17085836"
OUT=ROOT/"ML"/"dataset"/"processed"/"pretrain_v1"
MAP={"ZEAMX_healthy_leaves":"Maize - Healthy","ZEAMX_MSV000_Maize_streak_virus":"Maize - Streak Virus","ZEAMX_SETOTU_Exserohilum_turcicum":"Maize - Turcicum Leaf Blight"}
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--overwrite-versioned-outputs",action="store_true",
        help="Explicitly rebuild TARI candidate files under processed/pretrain_v1")
    args=parser.parse_args()
    versioned=[OUT/"external_evaluation_candidate_manifest.csv",OUT/"tari_exact_duplicate_exclusions.csv",OUT/"tari_source_metadata.json"]
    existing=[p for p in versioned if p.exists()]
    if existing and not args.overwrite_versioned_outputs:
        raise FileExistsError("Refusing to replace versioned TARI outputs; pass --overwrite-versioned-outputs after reviewing them: "+", ".join(map(str,existing)))
    rows=[]; exact_groups={}
    for folder,label in MAP.items():
        root=SOURCE/folder
        if not root.is_dir(): raise FileNotFoundError(root)
        imgs=sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg",".jpeg"})
        for p in imgs:
            record={"image_path":str(p.resolve()),"crop":"Maize","disease":label.split(" - ",1)[1],"label":label,
                "source":"TARI_Zenodo_17085836","record_id":hashlib.sha256(str(p.resolve()).casefold().encode()).hexdigest()[:16],
                "source_image_id":p.stem,"group_id":"UNVERIFIED:"+hashlib.sha256(p.stem.encode()).hexdigest()[:16],
                "group_status":"NO_SPECIMEN_OR_SESSION_METADATA","evaluation_status":"CANDIDATE_NOT_EXPERT_VERIFIED"}
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            exact_groups.setdefault(digest,[]).append(record)
    rows=[]; excluded=[]
    for digest,group in exact_groups.items():
        group.sort(key=lambda r:(r["label"],r["source_image_id"]))
        rows.append(group[0])
        for extra in group[1:]:
            excluded.append({**extra,"reason_code":"CONFIRMED_EXACT_DUPLICATE_SAME_LABEL","evidence":"SHA-256 byte identity","sha256":digest,
                             "representative_path":group[0]["image_path"],"action":"Exclude redundant record from candidate evaluation manifest; retain archive/source file"})
    counts={}
    for r in rows: counts[r["label"]]=counts.get(r["label"],0)+1
    raw_counts={"Maize - Healthy":53,"Maize - Streak Virus":81,"Maize - Turcicum Leaf Blight":85}
    expected={"Maize - Healthy":52,"Maize - Streak Virus":81,"Maize - Turcicum Leaf Blight":85}
    if counts!=expected: raise ValueError(f"Unexpected deduplicated class counts {counts}; expected {expected}")
    fields=list(rows[0])
    with (OUT/"external_evaluation_candidate_manifest.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    ex_fields=list(excluded[0]) if excluded else ["image_path","reason_code","evidence","sha256","representative_path","action"]
    with (OUT/"tari_exact_duplicate_exclusions.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=ex_fields,extrasaction="ignore"); w.writeheader(); w.writerows(excluded)
    (OUT/"tari_source_metadata.json").write_text(json.dumps({"dataset":"Image dataset of healthy and pathogen-affected maize leaves","doi":"10.5281/zenodo.17085836",
        "collector":"Tanzania Agricultural Research Institution (TARI)","license":"CC BY 4.0","citation":"Tanzania Agricultural Research Institution (TARI), Zenodo record 17085836 (2025)",
        "archive_image_counts_before_dedup":raw_counts,"class_counts_after_exact_dedup":counts,"exact_duplicate_exclusions":len(excluded),"source_groups":"Unknown; no plant/session identifiers supplied in the inspected archives","evaluation_decision":"Candidate only; not an evaluation manifest until expert annotation review and duplicate audit pass",
        "archive_md5":{"ZEAMX_healthy_leaves.zip":"458e0fa7a0ca51baa9584020dc81c2b6","ZEAMX_MSV000_Maize_streak_virus.zip":"38ba6152f274d8dae7d0c95becc1174a","ZEAMX_SETOTU_Exserohilum_turcicum.zip":"f307c7a66246c7125c4c660e03bee17d"}},indent=2)+"\n",encoding="utf-8")
    provenance=BASE/"PROVENANCE.md"
    text="""# TARI Zenodo maize image source

- Record: [Image dataset of healthy and pathogen-affected maize leaves](https://zenodo.org/records/17085836)
- DOI: 10.5281/zenodo.17085836
- Collector: Tanzania Agricultural Research Institution (TARI)
- License: Creative Commons Attribution 4.0 International. Credit TARI and cite this DOI when reusing/redistributing.
- Three downloaded archives are unchanged; published MD5 checksums were verified: healthy `458e0fa7a0ca51baa9584020dc81c2b6`, maize streak virus `38ba6152f274d8dae7d0c95becc1174a`, *Exserohilum turcicum* `f307c7a66246c7125c4c660e03bee17d`.
- Extracted JPEGs are retained in the sibling `extracted/` tree. No source file was modified or removed. `.DS_Store` files and the source PDF were retained but not indexed as images.
- One byte-identical same-label Healthy record is omitted from the versioned evaluation-candidate manifest and listed in `ML/dataset/processed/pretrain_v1/tari_exact_duplicate_exclusions.csv`. The source archives/extracted images remain intact.
- The candidate manifest is not an approved evaluation set pending expert label review and image-group/provenance clarification.
"""
    if provenance.exists() and provenance.read_text(encoding="utf-8") != text:
        raise FileExistsError(f"Refusing to replace edited provenance file: {provenance}")
    provenance.write_text(text,encoding="utf-8")
    print(json.dumps({"rows":len(rows),"class_counts":counts,"out":str(OUT/"external_evaluation_candidate_manifest.csv")},indent=2))
if __name__=="__main__": main()
