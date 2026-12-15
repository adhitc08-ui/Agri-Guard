"""Evaluate a saved classifier checkpoint on a supplied manifest."""
import argparse, json, time
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",required=True); p.add_argument("--manifest",required=True); p.add_argument("--mapping",default="ML/dataset/processed/experimental_v1/label_mapping.json"); p.add_argument("--output",required=True); args=p.parse_args()
    try: import torch
    except ImportError as e: raise SystemExit("PyTorch is required in an isolated environment") from e
    from agri_data import ManifestDataset,normalize_batch
    from model_factory import build_model
    from evaluation_metrics import classification_report, grouped_reports, calibration_and_rejection
    ck=torch.load(args.checkpoint,map_location="cpu",weights_only=False); labels=ck["labels"]
    size=ck.get("input_size",(224,224)); size=(size,size) if isinstance(size,int) else tuple(size)
    preprocessing=ck.get("preprocessing","letterbox")
    ds=ManifestDataset(args.manifest,args.mapping,size=size,training=False,preprocessing=preprocessing)
    if ds.labels!=labels: raise ValueError("Evaluation mapping differs from checkpoint labels")
    model=build_model(ck["architecture"],len(labels),pretrained=False); model.load_state_dict(ck["state_dict"]); model.eval()
    ys=[]; ps=[]; probs=[]; metadata=[]; forward_seconds=0.; forward_batches=0
    with torch.no_grad():
        for start in range(0,len(ds),32):
            items=[ds[i] for i in range(start,min(start+32,len(ds)))]; x=normalize_batch(np.stack([r["image"] for r in items])).transpose(0,3,1,2).copy()
            batch=torch.from_numpy(x).float()
            t=time.perf_counter(); logits=model(batch); forward_seconds+=time.perf_counter()-t; forward_batches+=1
            pr=torch.softmax(logits,dim=1).cpu().numpy()
            ys.extend([r["label_id"] for r in items]); ps.extend(logits.argmax(1).tolist()); probs.extend(pr.tolist())
            metadata.extend({"source":r["source"],"crop":r["crop"]} for r in items)
    report=classification_report(ys,ps,labels); report["by_source_and_crop"]=grouped_reports(ys,ps,metadata,labels)
    original=[i for i,m in enumerate(metadata) if not str(m["source"]).startswith("external:")]
    external=[i for i,m in enumerate(metadata) if str(m["source"]).startswith("external:")]
    report["original_source_test"]=classification_report([ys[i] for i in original],[ps[i] for i in original],labels) if original else None
    report["external_source_test"]=classification_report([ys[i] for i in external],[ps[i] for i in external],labels) if external else None
    report["by_source"]=report["by_source_and_crop"]["source"]; report["by_crop"]=report["by_source_and_crop"]["crop"]
    report["calibration_and_rejection"]=calibration_and_rejection(ys,probs,labels)
    report["manifest"]=args.manifest; report["checkpoint"]=args.checkpoint
    report["inference_latency"]={"device":"cpu","forward_seconds_total":forward_seconds,"forward_batches":forward_batches,
                                 "seconds_per_image":forward_seconds/max(len(ds),1),"images_per_second":len(ds)/max(forward_seconds,1e-12),
                                 "note":"Model forward only; excludes disk decoding and image preprocessing."}
    Path(args.output).parent.mkdir(parents=True,exist_ok=True); Path(args.output).write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("accuracy","balanced_accuracy","macro_f1","weighted_f1")},indent=2))
if __name__=="__main__": main()
