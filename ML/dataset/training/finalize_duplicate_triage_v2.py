"""Finalize conservative duplicate triage from the expensive v2 evidence pass.

High-confidence groups are algorithmic leakage-prevention groups, not claims of
biological or label correctness. The queue retains only actionable cross-label cases.
"""
import csv, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/"ML"/"dataset"/"processed"/"pretrain_v2"
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def write(p,fields,rows):
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def main():
    rows=read(OUT/"duplicate_evidence_v2.csv")
    for r in rows:
        high=(int(r["homography_inliers"])>=12 and float(r["inlier_ratio"])>=.50 and float(r["overlap_fraction"])>=.30 and float(r["aligned_ssim"])>=.84)
        related=(int(r["homography_inliers"])>=7 and float(r["inlier_ratio"])>=.30) or float(r["embedding_cosine"])>=.985
        cross=r["cross_label"] in ("True","true","1")
        if high: cls="HIGH_CONFIDENCE_GEOMETRIC_PHOTO_RELATION"
        elif related: cls="PROBABLE_RELATED_PHOTOGRAPHS"
        elif cross and (float(r["embedding_cosine"])>=.92 or int(r["homography_inliers"])>=4): cls="UNRESOLVED_POSSIBLE_RELATION"
        elif float(r["embedding_cosine"])>=.90 or int(r["homography_inliers"])>=3: cls="UNRESOLVED_POSSIBLE_RELATION"
        else: cls="LOW_EVIDENCE_P_HASH_CANDIDATE"
        r["evidence_class"]=cls
        r["review_priority"]=("HIGH" if cross and cls!="LOW_EVIDENCE_P_HASH_CANDIDATE" else "NONE")
        r["recommended_action"]=("Manual label adjudication required; use the pair as one conservative split group pending decision." if high and cross else
            "Compare originals and capture provenance; keep out of holdouts until resolved." if cross and cls!="LOW_EVIDENCE_P_HASH_CANDIDATE" else
            "Keep in the same conservative split group; no label decision inferred." if high else
            "No manual action prioritized; original v1 policy keeps pHash candidates out of evaluation." if not cross else
            "Low similarity evidence; no manual action prioritized, but this is not proof of independence.")
    fields=list(rows[0])
    write(OUT/"duplicate_evidence_v2.csv",fields,rows)
    # Only cross-label pairs that retain meaningful photo-relation evidence reach
    # humans. Same-label uncertain pairs stay train-only under the inherited v1 lock.
    queue=[r for r in rows if r["cross_label"] in ("True","true","1") and (
        r["evidence_class"] in {"HIGH_CONFIDENCE_GEOMETRIC_PHOTO_RELATION","PROBABLE_RELATED_PHOTOGRAPHS"} or
        (r["evidence_class"]=="UNRESOLVED_POSSIBLE_RELATION" and (float(r["embedding_cosine"])>=.92 or int(r["homography_inliers"])>=4)))]
    queue.sort(key=lambda r:(r["evidence_class"]!="HIGH_CONFIDENCE_GEOMETRIC_PHOTO_RELATION",-int(r["homography_inliers"]),-float(r["embedding_cosine"])))
    write(OUT/"duplicate_human_review_queue_v2.csv",fields,queue)
    high=[r for r in rows if r["evidence_class"]=="HIGH_CONFIDENCE_GEOMETRIC_PHOTO_RELATION"]
    edges={(r["image_1"].casefold(),r["image_2"].casefold()) for r in high}; edges|={(b,a) for a,b in list(edges)}
    groups=[]
    for r in high:
        a,b=r["image_1"],r["image_2"]; touch=[g for g in groups if a in g or b in g]; proposed={a,b}.union(*touch) if touch else {a,b}; m=sorted(proposed,key=str.casefold)
        if all((m[i].casefold(),m[j].casefold()) in edges for i in range(len(m)) for j in range(i+1,len(m))):
            groups=[g for g in groups if g not in touch];groups.append(set(m))
    gr=[]
    for i,g in enumerate(groups,1):
        for p in sorted(g,key=str.casefold):
            r=next(x for x in rows if x["image_1"].casefold()==p.casefold() or x["image_2"].casefold()==p.casefold())
            if r["image_1"].casefold()==p.casefold(): label,source=r["label_1"],r["source_1"]
            else:label,source=r["label_2"],r["source_2"]
            gr.append({"relation_group_id":f"auto-geom-v2-{i:04d}","image_path":p,"label":label,"source":source,"group_status":"AUTOMATED_HIGH_CONFIDENCE_RELATION_NOT_EXPERT_OR_MANUAL_LABEL_VERIFICATION"})
    gf=["relation_group_id","image_path","label","source","group_status"]
    write(OUT/"high_confidence_relation_groups_v2.csv",gf,gr)
    # Do not retain an output file whose "verified" name overstates automated evidence.
    old=OUT/"verified_duplicate_groups_v2.csv"
    if old.exists(): old.unlink()
    summary={"candidate_pairs":len(rows),"high_confidence_geometric_pairs":len(high),"probable_related_pairs":sum(r["evidence_class"]=="PROBABLE_RELATED_PHOTOGRAPHS" for r in rows),"unresolved_pairs":sum(r["evidence_class"]=="UNRESOLVED_POSSIBLE_RELATION" for r in rows),"low_evidence_candidates":sum(r["evidence_class"]=="LOW_EVIDENCE_P_HASH_CANDIDATE" for r in rows),"cross_label_candidates":sum(r["cross_label"] in ("True","true","1") for r in rows),"cross_label_human_review_cases":len(queue),"high_confidence_relation_groups":len(groups),"relation_group_members":len(gr),"decision_limit":"All thresholds are automated triage evidence. Group only for conservative split isolation; do not infer disease-label correctness or call records independent from lack of a match."}
    (OUT/"duplicate_evidence_summary_v2.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
