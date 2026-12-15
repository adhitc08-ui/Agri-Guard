"""Compare safe image-loading throughput using train-only rows."""
import json
import time
from pathlib import Path
import psutil
from torch.utils.data import DataLoader, Subset
from agri_data import ManifestDataset

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ML" / "dataset" / "processed" / "experimental_v1"
OUT = ROOT / "ML" / "dataset" / "models" / "experimental_v1"


def main():
    before = psutil.virtual_memory().available
    if before < 1.75 * 1024**3:
        raise RuntimeError(f"Refusing worker profile with <1.75 GiB free: {before/1024**3:.2f} GiB")
    ds = ManifestDataset(DATA / "training_manifest.csv", DATA / "label_mapping.json", size=(224,224), training=True, seed=42)
    indexes = [round(i*(len(ds)-1)/63) for i in range(64)]
    outputs=[]
    for workers in (0,1):
        loader=DataLoader(Subset(ds,indexes),batch_size=8,shuffle=False,num_workers=workers,prefetch_factor=2 if workers else None)
        start=time.perf_counter(); seen=0
        for batch in loader:
            seen+=len(batch["label_id"])
        seconds=time.perf_counter()-start
        outputs.append({"workers":workers,"batch_size":8,"images":seen,"seconds":seconds,"images_per_second":seen/seconds})
        del loader
    result={"scope":"64 deterministic training rows only; no validation/test rows opened","measurements":outputs,
            "available_ram_start_gib":before/1024**3,"available_ram_end_gib":psutil.virtual_memory().available/1024**3,
            "recommendation":"Use one worker only if it improves throughput and leaves at least 1.5 GiB available RAM; otherwise use zero workers."}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"dataloader_profile.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))

if __name__=="__main__": main()
