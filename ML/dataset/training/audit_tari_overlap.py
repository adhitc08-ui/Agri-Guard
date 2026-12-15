"""Check TARI candidate images for integrity and near-duplicate overlap with AgriGuard."""
import csv, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; D=ROOT/"ML"/"dataset"
ORIGINAL=D/"processed"/"clean_manifest.csv"; ADD=D/"processed"/"pretrain_v1"/"external_evaluation_candidate_manifest.csv"
BASE=D/"raw_additional"/"tari_zenodo_17085836"; AUDIT=D/"processed"/"pretrain_v1"/"tari_combined_audit"
def main():
    rows=[]
    for p in (ORIGINAL,ADD):
        with p.open(encoding="utf-8-sig",newline="") as f: rows.extend(csv.DictReader(f))
    manifest=BASE/"combined_clean_and_tari_manifest.csv"
    with manifest.open("w",encoding="utf-8-sig",newline="") as f:
        fields=["image_path","crop","disease","label","source"]
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows({k:r[k] for k in fields} for r in rows)
    script=ROOT/"ML"/"dataset"/"training"/"audit_dataset_quality.py"
    subprocess.run([sys.executable,str(script),"--manifest",str(manifest),"--output-dir",str(AUDIT)],cwd=ROOT,check=True)
if __name__=="__main__": main()
