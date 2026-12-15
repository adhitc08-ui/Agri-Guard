"""Summarize strong-similarity evidence into reversible per-image candidate flags."""
import csv,json
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/"ML"/"dataset"/"processed"/"pretrain_v2"
def read(p):
 with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
inventory=read(OUT/"external_candidate_inventory_v2.csv"); evidence=read(OUT/"external_strong_duplicate_evidence_v2.csv")
strength={"LOW_EVIDENCE_P_HASH_CANDIDATE":0,"UNRESOLVED_POSSIBLE_RELATION":1,"PROBABLE_RELATED_PHOTOGRAPHS":2,"HIGH_CONFIDENCE_GEOMETRIC_PHOTO_RELATION":3}
by_path=defaultdict(list);scope_counts=Counter()
for e in evidence:
 if e.get("exact_sha256_match") in ("True","true","1"):continue
 scope=e["scope"]; scope_counts[(scope,e["evidence_class"])]+=1
 paths=(e["image_1"],) if scope=="BASE_VS_EXTERNAL" else (e["image_1"],e["image_2"])
 for p in paths:by_path[p.casefold()].append(e["evidence_class"])
uninvestigated={"maize_multiformat_2026"}
for r in inventory:
 classes=by_path.get(r["image_path"].casefold(),[])
 if classes:
  best=max(classes,key=lambda c:strength[c])
  status={3:"HIGH_CONFIDENCE_PHOTO_RELATION",2:"PROBABLE_PHOTO_RELATION",1:"UNRESOLVED_PHOTO_RELATION",0:"LOW_EVIDENCE_PHASH_ONLY"}[strength[best]]
 elif r["phash_candidate_within_dataset"]=="YES" and r["candidate_dataset"] in uninvestigated:
  status="HIGH_VOLUME_P_HASH_RELATIONS_UNSCREENED"
 else:status="NO_STRONG_PHOTO_RELATION_FOUND"
 r["photometric_relation_status"]=status
 r["candidate_after_exact_and_strong_relation_screen"]=(r["decode_status"]=="DECODES" and r["augmented_or_derivative_path_flag"].casefold()!="true" and bool(r.get("label")) and r.get("unique_byte_representative") in ("True",True) and r.get("exact_duplicate_group_label_consistent") in ("True",True) and status in {"NO_STRONG_PHOTO_RELATION_FOUND","LOW_EVIDENCE_PHASH_ONLY"})
fields=list(inventory[0])
for x in ("photometric_relation_status","candidate_after_exact_and_strong_relation_screen"):
 if x not in fields:fields.append(x)
with (OUT/"external_candidate_inventory_v2.csv").open("w",encoding="utf-8-sig",newline="") as f:
 w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(inventory)
coverage=defaultdict(Counter)
for r in inventory:
 if r.get("label"):
  c=coverage[(r["candidate_dataset"],r["label"])]
  c["decodable_nonaug_files"]+=int(r["decode_status"]=="DECODES" and r["augmented_or_derivative_path_flag"].casefold()!="true")
  c["unique_byte_representatives"]+=int(r.get("unique_byte_representative") in ("True",True))
  c["strong_screen_candidates"]+=int(r.get("candidate_after_exact_and_strong_relation_screen") in ("True",True))
  c["verified_specimen_groups"]+=0
with (OUT/"external_strong_screen_class_coverage_v2.csv").open("w",encoding="utf-8-sig",newline="") as f:
 fields2=["candidate_dataset","label","decodable_nonaug_files","unique_byte_representatives","strong_screen_candidates","verified_specimen_groups"]
 w=csv.DictWriter(f,fieldnames=fields2);w.writeheader()
 for (ds,l),c in sorted(coverage.items()):w.writerow({"candidate_dataset":ds,"label":l,**c})
summary={"external_records":len(inventory),"strong_screen_candidate_files":sum(r.get("candidate_after_exact_and_strong_relation_screen") in ("True",True) for r in inventory),"verified_independent_specimens":0,"candidate_counts_are":"unique-byte, decodable, non-augmented, source-label-mapped file candidates with no strong/probable/unresolved similarity link in the screened pairs; this is not specimen independence or label approval","pair_counts_by_scope_and_class":[{"scope":k[0],"evidence_class":k[1],"count":v} for k,v in sorted(scope_counts.items())],"unscreened_high_volume_dataset":"maize_multiformat_2026; all pHash related images remain withheld from independent candidate counts","warning":"Low-evidence pHash alone is not considered a confirmed relation; no original is deleted, relabeled or promoted into active split manifests."}
(OUT/"external_strong_duplicate_summary_v2.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
print(json.dumps(summary,indent=2))
