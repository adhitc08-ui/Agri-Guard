"""Find same-source pHash<=6 pairs in newly acquired candidate datasets."""
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/"ML"/"dataset"/"processed"/"pretrain_v2"
with (OUT/"external_candidate_inventory_v2.csv").open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
groups=defaultdict(list)
for r in rows:
    if r.get("phash") and not r.get("decode_status","").startswith("CORRUPT"): groups[r["candidate_dataset"]].append(r)
pairs=[]
for ds,items in sorted(groups.items()):
    hashes=np.asarray([int(r["phash"],16) for r in items],dtype=np.uint64)
    for i,r in enumerate(items[:-1]):
        distances=np.bitwise_count(np.bitwise_xor(hashes[i+1:],hashes[i]))
        for j in np.flatnonzero(distances<=6)+i+1:
            s=items[int(j)]
            pairs.append({"candidate_dataset":ds,"image_1":r["image_path"],"label_1":r.get("label",""),"image_2":s["image_path"],"label_2":s.get("label",""),"phash_distance":int(distances[j-i-1]),"exact_sha256_match":r.get("sha256")==s.get("sha256"),"status":"CANDIDATE_ONLY_REVIEW_SOURCE_AND_CAPTURE_RELATION"})
        if i and i%1000==0:print(f"{ds}: {i}/{len(items)}",flush=True)
fields=["candidate_dataset","image_1","label_1","image_2","label_2","phash_distance","exact_sha256_match","status"]
with (OUT/"external_internal_phash_candidates_v2.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(pairs)
exact=[r for r in pairs if r["exact_sha256_match"]]
summary={"candidate_records":len(rows),"same_source_phash_le6_pairs":len(pairs),"same_source_exact_hash_pairs":len(exact),"pairs_by_dataset":{ds:sum(p["candidate_dataset"]==ds for p in pairs) for ds in sorted(groups)},"warning":"pHash pairs are not confirmed duplicates; retain source files and review before grouping or exclusion."}
(OUT/"external_internal_phash_summary_v2.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
print(json.dumps(summary,indent=2))
