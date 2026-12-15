"""Cache fixed V1 logits and compare crop constraints; test results are diagnostic only."""
import sys,json
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from agri_data import ManifestDataset,normalize_batch
from model_factory import build_model
from evaluation_metrics import classification_report,grouped_reports
root=Path(__file__).resolve().parents[3]; out=root/'ML/dataset/models/deployment_diagnostics'; out.mkdir(exist_ok=True)
torch.set_num_threads(2)
ck=torch.load(root/'ML/dataset/models/experimental_v1/best.pt',map_location='cpu',weights_only=False)
labels=ck['labels']; model=build_model(ck['architecture'],len(labels),pretrained=False); model.load_state_dict(ck['state_dict']); model.eval()
reports={}
for split in ['validation','test']:
 ds=ManifestDataset(root/f'ML/dataset/processed/experimental_v1/{split}_manifest.csv',root/'ML/dataset/processed/experimental_v1/label_mapping.json',preprocessing=ck['preprocessing'])
 cache=out/f'v1_{split}_logits.npy'
 if cache.exists(): logits=np.load(cache)
 else:
  chunks=[]
  with torch.inference_mode():
   for start in range(0,len(ds),32):
    items=[ds[i] for i in range(start,min(start+32,len(ds)))]; x=normalize_batch(np.stack([r['image'] for r in items])).transpose(0,3,1,2).copy(); chunks.append(model(torch.from_numpy(x).float()).numpy())
  logits=np.concatenate(chunks); np.save(cache,logits)
 ys=[labels.index(r['label']) for r in ds.rows]; masked=logits.copy()
 for i,r in enumerate(ds.rows):
  masked[i,[j for j,label in enumerate(labels) if not label.startswith(r['crop']+' - ')]]=-1e9
 reports[split]={}
 for name,pr in [('unconstrained',logits.argmax(1)),('crop_constrained',masked.argmax(1))]:
  report=classification_report(ys,pr.tolist(),labels); report['by_source']=grouped_reports(ys,pr.tolist(),ds.rows,labels)['source']; reports[split][name]=report
 print(split,{k:{m:v[m] for m in ['accuracy','macro_f1','balanced_accuracy']} for k,v in reports[split].items()},flush=True)
reports['note']='Test previously examined; diagnostic comparison only. Crop supplied by user at inference, true crop used here assumes correct selection.'
(out/'v1_crop_comparison.json').write_text(json.dumps(reports,indent=2))
