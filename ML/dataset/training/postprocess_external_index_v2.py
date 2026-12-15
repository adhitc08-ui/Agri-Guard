"""Add exact-duplicate/provisional independence flags to the external index."""
import csv,json
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/"ML"/"dataset"/"processed"/"pretrain_v2"
import sys
sys.path.insert(0,str(ROOT/"ML"/"dataset"/"training"))
from index_external_datasets_v2 import get_label
INV=OUT/"external_candidate_inventory_v2.csv"; PAIRS=OUT/"external_vs_existing_duplicate_candidates_v2.csv"
INTERNAL=OUT/"external_internal_phash_candidates_v2.csv"
with INV.open(encoding="utf-8-sig",newline="") as f:
    rd=csv.DictReader(f); rows=list(rd); fields=rd.fieldnames or []
for r in rows:
    ds=r["candidate_dataset"]
    label,note=get_label(Path(r["image_path"]),ds)
    r["label"]=label;r["label_mapping_note"]=note;r["source_label_raw"]=Path(r["image_path"]).parent.name
    r.setdefault("exact_duplicate_within_dataset","NO");r.setdefault("exact_duplicate_across_candidate_sources","NO")
    r.setdefault("exact_duplicate_with_existing_manifest","NO");r.setdefault("phash_candidate_with_existing_manifest","NO")
groups=defaultdict(list)
for r in rows:
    if r.get("sha256"):groups[r["sha256"].casefold()].append(r)
sha_by_path={r["image_path"]:r.get("sha256","").casefold() for r in rows}
for members in groups.values():
    datasets={r["candidate_dataset"] for r in members};labels={r.get("label","") for r in members};source_labels={r.get("source_label_raw","") for r in members}
    representative=min(members,key=lambda r:r["image_path"].casefold())
    for r in members:
        r["exact_duplicate_group_id"]="sha256:"+r["sha256"][:16]
        r["exact_duplicate_group_size"]=len(members)
        r["exact_duplicate_group_label_consistent"]=(len(labels)==1 and (bool(next(iter(labels))) or len(source_labels)==1))
        r["unique_byte_representative"]=(r is representative and len(labels)==1 and (bool(next(iter(labels))) or len(source_labels)==1))
        if len(members)>1 and sum(x["candidate_dataset"]==r["candidate_dataset"] for x in members)>1:r["exact_duplicate_within_dataset"]="YES"
        if len(datasets)>1:r["exact_duplicate_across_candidate_sources"]="YES"
pair_paths=set();exact_paths=set()
if PAIRS.exists():
    with PAIRS.open(encoding="utf-8-sig",newline="") as f:
        for p in csv.DictReader(f):
            pair_paths.add(p["external_path"])
            if p.get("exact_sha256_match","").casefold() in ("true","1","yes"):exact_paths.add(p["external_path"])
within_paths=set()
if INTERNAL.exists():
    with INTERNAL.open(encoding="utf-8-sig",newline="") as f:
        for p in csv.DictReader(f):
            if sha_by_path.get(p["image_1"]) and sha_by_path.get(p["image_1"])==sha_by_path.get(p["image_2"]):continue
            within_paths.update((p["image_1"],p["image_2"]))
for r in rows:
    if r["image_path"] in exact_paths:r["exact_duplicate_with_existing_manifest"]="YES"
    if r["image_path"] in pair_paths:r["phash_candidate_with_existing_manifest"]="YES"
    r["phash_candidate_within_dataset"]="YES" if r["image_path"] in within_paths else "NO"
    representative=r.get("unique_byte_representative",False)
    r["preliminary_independent_candidate"]=(r["decode_status"]=="DECODES" and r["augmented_or_derivative_path_flag"].casefold()!="true" and bool(r.get("label")) and bool(representative) and r["exact_duplicate_group_label_consistent"] and all(r[x]=="NO" for x in ("exact_duplicate_across_candidate_sources","exact_duplicate_with_existing_manifest","phash_candidate_with_existing_manifest","phash_candidate_within_dataset")))
for name in ("source_label_raw","exact_duplicate_within_dataset","exact_duplicate_across_candidate_sources","exact_duplicate_with_existing_manifest","phash_candidate_with_existing_manifest","phash_candidate_within_dataset","exact_duplicate_group_id","exact_duplicate_group_size","exact_duplicate_group_label_consistent","unique_byte_representative","preliminary_independent_candidate"):
    if name not in fields:fields.append(name)
with INV.open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
exact_group_rows=[];conflicts=[]
for h,members in groups.items():
    if len(members)<2:continue
    labs=sorted({r.get("label","") for r in members});raws=sorted({r.get("source_label_raw","") for r in members});consistent=len(labs)==1 and (bool(labs[0]) or len(raws)==1)
    row={"exact_duplicate_group_id":"sha256:"+h[:16],"candidate_dataset":";".join(sorted({r["candidate_dataset"] for r in members})),"label_set":";".join(labs),"source_label_set":";".join(raws),"member_count":len(members),"label_consistent":consistent,"representative_path":min((r["image_path"] for r in members),key=str.casefold) if consistent else "","member_paths":" || ".join(sorted((r["image_path"] for r in members),key=str.casefold)),"recommended_action":"Retain one representative in a derived manifest only after source review; keep originals untouched." if consistent else "Expert-adjudicate source label conflict; do not select a label or representative."}
    exact_group_rows.append(row)
    if len(labs)>1:conflicts.append(row)
gf=["exact_duplicate_group_id","candidate_dataset","label_set","source_label_set","member_count","label_consistent","representative_path","member_paths","recommended_action"]
with (OUT/"external_exact_duplicate_groups_v2.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=gf);w.writeheader();w.writerows(exact_group_rows)
with (OUT/"external_exact_duplicate_label_conflicts_v2.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=gf);w.writeheader();w.writerows(conflicts)
counts=Counter((r["candidate_dataset"],r.get("label",""),r["decode_status"],r["augmented_or_derivative_path_flag"]) for r in rows)
summary={"records":len(rows),"decodable":sum(r["decode_status"]=="DECODES" for r in rows),"supported_label_mapped":sum(bool(r.get("label")) for r in rows),"unique_byte_groups":len({h for h in groups}),"exact_duplicate_groups":len(exact_group_rows),"exact_duplicate_label_conflicts":len(conflicts),"unique_label_consistent_image_representatives":sum(bool(r.get("unique_byte_representative")) for r in rows),"preliminary_candidate_rows_after_exact_and_phash_screen":sum(bool(r["preliminary_independent_candidate"]) for r in rows),"verified_independent_specimens":0,"specimen_status":"UNKNOWN; no plant/session grouping metadata available","exact_duplicate_rows_within_source":sum(r["exact_duplicate_within_dataset"]=="YES" for r in rows),"exact_duplicate_rows_across_candidate_sources":sum(r["exact_duplicate_across_candidate_sources"]=="YES" for r in rows),"exact_duplicate_rows_with_existing_manifest":sum(r["exact_duplicate_with_existing_manifest"]=="YES" for r in rows),"phash_candidate_rows_with_existing_manifest":sum(r["phash_candidate_with_existing_manifest"]=="YES" for r in rows),"phash_candidate_rows_within_dataset":sum(r["phash_candidate_within_dataset"]=="YES" for r in rows),"counts":[{"dataset":k[0],"label":k[1],"decode_status":k[2],"derivative_flag":k[3],"count":n} for k,n in sorted(counts.items())],"caveat":"No image is automatically removed, relabeled or admitted to a split; file-level independence is not specimen-level independence."}
(OUT/"external_candidate_inventory_summary_v2.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
print(json.dumps(summary,indent=2))
