import torch,onnx,onnxruntime as ort,json,time,csv,sys
import numpy as np
from pathlib import Path
from torchvision import models,transforms
from PIL import Image,ImageOps
root=Path('../../ML')
sys.path.insert(0,str(root/'dataset/training'))
from evaluation_metrics import classification_report
torch.set_num_threads(2)
opts=ort.SessionOptions()
opts.intra_op_num_threads=2
for k,folder,manifest in [('pest','pest/models','pest/processed/test.csv'),('disease','dataset/models/experimental_v1','dataset/processed/experimental_v1/test_manifest.csv')]:
 ck=torch.load(root/folder/'best.pt',map_location='cpu',weights_only=False)
 labels=ck.get('labels',ck.get('class_names'))
 assert ck['architecture']=='mobilenet_v3_small'
 model=models.mobilenet_v3_small(weights=None,num_classes=len(labels))
 model.load_state_dict(ck.get('state_dict',ck.get('model_state_dict')))
 model.eval()
 file=Path('models/'+k+'.onnx')
 torch.onnx.export(model,torch.zeros(1,3,224,224),str(file),opset_version=17,dynamo=False,input_names=['image'],output_names=['logits'])
 onnx.checker.check_model(str(file))
 ops=sorted({n.op_type for n in onnx.load(str(file)).graph.node})
 file.with_suffix('.json').write_text(json.dumps(dict(labels=labels,resize=256 if k=='disease' else [224,224],crop=224,mean=[.485,.456,.406],std=[.229,.224,.225],ops=ops)))
 print(k,file.stat().st_size,ops,flush=True)
for k,folder,manifest in [('pest','pest/models','pest/processed/test.csv'),('disease','dataset/models/experimental_v1','dataset/processed/experimental_v1/test_manifest.csv')]:
 file=Path('models/'+k+'.onnx')
 labels=json.loads(file.with_suffix('.json').read_text())['labels']
 ck=torch.load(root/folder/'best.pt',map_location='cpu',weights_only=False)
 model=models.mobilenet_v3_small(weights=None,num_classes=len(labels))
 model.load_state_dict(ck.get('state_dict',ck.get('model_state_dict')))
 model.eval()
 start=time.perf_counter()
 sess=ort.InferenceSession(str(file),opts,providers=['CPUExecutionProvider'])
 load=time.perf_counter()-start
 tf=models.MobileNet_V3_Small_Weights.DEFAULT.transforms() if k=='disease' else transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
 ys=[];a=[];b=[];elapsed=0
 with torch.inference_mode():
  for r in csv.DictReader(open(root/manifest,encoding='utf-8-sig')):
   with Image.open(r['image_path']) as im:x=tf(ImageOps.exif_transpose(im).convert('RGB'))[None]
   ys.append(labels.index(r['label']))
   a.append(model(x)[0].numpy())
   start=time.perf_counter()
   b.append(sess.run(None,{'image':x.numpy()})[0][0])
   elapsed+=time.perf_counter()-start
 a,b=map(np.array,(a,b))
 result=dict(n=len(a),bytes=file.stat().st_size,load_ms=load*1000,mean_ms=elapsed*1000/len(a),agreement=float((a.argmax(1)==b.argmax(1)).mean()),max_logit=float(abs(a-b).max()),max_prob=float((torch.tensor(a).softmax(1)-torch.tensor(b).softmax(1)).abs().max()))
 print(k,result,flush=True)
 for key,v in [('torch',a),('onnx',b)]:result[key]=classification_report(ys,v.argmax(1).tolist(),labels)
 Path('../'+k+'-parity.json').write_text(json.dumps(result,indent=2))
