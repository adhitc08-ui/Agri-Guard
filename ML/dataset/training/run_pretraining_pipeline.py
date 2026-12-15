"""Single safe entry point for audit, reversible manifests, docs and smoke tests."""
import argparse, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
def main():
    p=argparse.ArgumentParser(); p.add_argument("--overwrite-versioned-outputs",action="store_true",
        help="Explicitly rebuild files under processed/pretrain_v1; source images and clean_manifest remain read-only")
    args=p.parse_args(); out=ROOT/"ML"/"dataset"/"processed"/"pretrain_v1"
    if out.exists() and any(out.iterdir()) and not args.overwrite_versioned_outputs:
        p.error(f"{out} already contains versioned outputs; inspect them and pass --overwrite-versioned-outputs to rebuild")
    steps=[
        ["ML/dataset/training/audit_dataset_quality.py","--output-dir",str(out/"audit")],
        ["ML/dataset/training/deep_image_inventory.py","--output-dir",str(out)],
        ["ML/dataset/training/prepare_pretraining_pipeline.py","--audit-dir",str(out/"audit")]+( ["--overwrite-versioned-outputs"] if args.overwrite_versioned_outputs else []),
        ["ML/dataset/training/make_augmentation_preview.py"],
    ]
    if (ROOT/"ML"/"dataset"/"raw_additional"/"tari_zenodo_17085836"/"extracted").is_dir():
        steps.extend([
            ["ML/dataset/training/prepare_tari_candidate.py"]+( ["--overwrite-versioned-outputs"] if args.overwrite_versioned_outputs else []),
            ["ML/dataset/training/audit_tari_overlap.py"],
            ["ML/dataset/training/summarize_tari_audit.py"],
        ])
    steps.extend([["ML/dataset/training/generate_pretraining_docs.py"],
                  ["-m","unittest","ML.dataset.training.tests.test_pretraining_pipeline","-v"]])
    for i,step in enumerate(steps,1):
        cmd=[sys.executable,*step]; print(f"[{i}/{len(steps)}] {' '.join(step)}",flush=True)
        subprocess.run(cmd,cwd=ROOT,check=True)
    print(f"Pipeline complete. No model training was run. Outputs: {out}")
if __name__=="__main__": main()
