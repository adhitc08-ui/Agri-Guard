"""Load real v2 rows, batch/preprocess them and run a CPU-only forward pass (no training)."""
import csv,json,platform,sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[3]; V2=ROOT/"ML"/"dataset"/"processed"/"pretrain_v2"
sys.path.insert(0,str(ROOT/"ML"/"dataset"/"training"))
from agri_data import ManifestDataset,normalize_batch
from model_factory import build_model
manifest=V2/"training_manifest_v2.csv"; mapping=V2/"canonical_label_mapping_v2.json"
ds=ManifestDataset(manifest,mapping,size=(224,224),training=False)
if len(ds)<2:raise ValueError("Expected at least two real training rows")
batch=next(iter(DataLoader(ds,batch_size=2,shuffle=False,num_workers=0)))
x=normalize_batch(batch["image"].numpy()).transpose(0,3,1,2).copy()
model=build_model("mobilenet_v3_small",len(ds.labels),pretrained=False).cpu().eval()
with torch.inference_mode():logits=model(torch.from_numpy(x).float())
result={"python":platform.python_version(),"torch":torch.__version__,"torchvision":__import__("torchvision").__version__,"cuda_available":torch.cuda.is_available(),"device":"cpu","manifest_rows":len(ds),"label_count":len(ds.labels),"batch_images_shape":list(batch["image"].shape),"batch_image_dtype":str(batch["image"].dtype),"model_input_shape":list(x.shape),"logits_shape":list(logits.shape),"all_logits_finite":bool(torch.isfinite(logits).all()),"label_ids":batch["label_id"].tolist(),"sample_sources":list(batch["source"]),"training_optimizer_steps":0}
if result["logits_shape"]!=[2,25] or not result["all_logits_finite"]:raise AssertionError(result)
(V2/"cpu_data_model_smoke_v2.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
print(json.dumps(result,indent=2))
