import csv,json,hashlib
from pathlib import Path
from collections import defaultdict
from PIL import Image
import torch
root=Path('ML/pest'); mapping=json.loads((root/'processed/class_mapping.json').read_text())
seen={k:defaultdict(set) for k in ['image_path','sha256','group_id']}; counts={}; errors=[]
for split,name in [('train','train.csv'),('val','val.csv'),('test','test.csv')]:
 rows=list(csv.DictReader((root/'processed'/name).open(encoding='utf-8-sig'))); counts[split]=len(rows)
 for r in rows:
  p=Path(r['image_path'])
  try:
   assert mapping[r['label']]==int(r['class_id']) and r['split']==split
   assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
   with Image.open(p) as im: im.load()
   for k in seen: seen[k][r[k]].add(split)
  except Exception as e: errors.append({'path':str(p),'error':repr(e)})
leakage={k:sum(len(v)>1 for v in groups.values()) for k,groups in seen.items()}
ck=torch.load(root/'models/best.pt',map_location='cpu',weights_only=True)
assert ck['class_mapping']==mapping
config={k:ck[k] for k in ['architecture','class_names','class_mapping','image_size','resize','mean','std']}
config.update(exif_transpose=True,color_mode='RGB',interpolation='bilinear',checkpoint='best.pt')
(root/'models/inference_config.json').write_text(json.dumps(config,indent=2))
result={'counts':counts,'errors':errors,'cross_split_conflicts':leakage,'checkpoint_epoch':ck['epoch']}
(root/'models/integrity_check.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result))
assert not errors and not any(leakage.values())
