"""Train-manifest-only gradient/checkpoint sanity check for both transfer stages."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from agri_data import ManifestDataset, normalize_batch
from evaluation_metrics import classification_report
from model_factory import build_model

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/"ML"/"dataset"/"processed"/"experimental_v1"
OUT=ROOT/"ML"/"dataset"/"models"/"experimental_v1"/"sanity_check"


def freeze_bn(model):
    for module in model.modules():
        if isinstance(module,nn.BatchNorm2d):
            module.eval()
            for p in module.parameters(): p.requires_grad=False


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    OUT.mkdir(parents=True,exist_ok=True)
    mapping=json.loads((DATA/"label_mapping.json").read_text(encoding="utf-8")); labels=mapping["labels"]
    ds=ManifestDataset(DATA/"training_manifest.csv",DATA/"label_mapping.json",size=(224,224),training=True,seed=42,
                       augmentation={"horizontal_flip_probability":.5,"rotation_degrees":10,"brightness_range":[.92,1.08],"contrast_range":[.92,1.08]},
                       preprocessing="imagenet_resize_center_crop")
    # Deliberately use a few training-only samples for a bounded smoke check.
    samples=[ds[i] for i in range(4)]
    x=normalize_batch(np.stack([s["image"] for s in samples])).transpose(0,3,1,2).copy()
    x=torch.from_numpy(x).float(); y=torch.tensor([s["label_id"] for s in samples],dtype=torch.long)
    model=build_model("mobilenet_v3_small",25,pretrained=True)
    loss_fn=nn.CrossEntropyLoss()
    start=time.perf_counter()

    for p in model.features.parameters(): p.requires_grad=False
    for p in model.classifier.parameters(): p.requires_grad=True
    freeze_bn(model); model.train(); freeze_bn(model)
    optimizer=torch.optim.AdamW(model.classifier.parameters(),lr=3e-4)
    before_head=model.classifier[3].weight.detach().clone()
    logits=model(x); loss=loss_fn(logits,y)
    if logits.shape!=(4,25) or not torch.isfinite(loss): raise AssertionError("Stage A output/loss invalid")
    loss.backward()
    if any(p.grad is not None for p in model.features.parameters()): raise AssertionError("Frozen backbone received gradients in Stage A")
    if model.classifier[3].weight.grad is None or not torch.isfinite(model.classifier[3].weight.grad).all(): raise AssertionError("Classifier gradient missing/non-finite in Stage A")
    optimizer.step()
    if torch.equal(before_head,model.classifier[3].weight.detach()): raise AssertionError("Stage A optimizer did not update the classifier")
    stage_a_loss=float(loss.detach())

    for block in list(model.features.children())[-4:]:
        for p in block.parameters(): p.requires_grad=True
    freeze_bn(model); model.train(); freeze_bn(model)
    feature_params=[p for p in model.features.parameters() if p.requires_grad]
    optimizer_b=torch.optim.AdamW([{"params":feature_params,"lr":3e-5},{"params":model.classifier.parameters(),"lr":3e-4}])
    probe=feature_params[0]; before_feature=probe.detach().clone()
    bn_before=[m.running_mean.detach().clone() for m in model.modules() if isinstance(m,nn.BatchNorm2d) and m.running_mean is not None]
    logits_b=model(x); loss_b=loss_fn(logits_b,y)
    if logits_b.shape!=(4,25) or not torch.isfinite(loss_b): raise AssertionError("Stage B output/loss invalid")
    loss_b.backward()
    if probe.grad is None or not torch.isfinite(probe.grad).all(): raise AssertionError("Unfrozen feature gradient missing/non-finite")
    optimizer_b.step()
    if torch.equal(before_feature,probe.detach()): raise AssertionError("Stage B optimizer did not update the selected backbone")
    bn_after=[m.running_mean.detach().clone() for m in model.modules() if isinstance(m,nn.BatchNorm2d) and m.running_mean is not None]
    if any(not torch.equal(a,b) for a,b in zip(bn_before,bn_after)): raise AssertionError("Frozen BatchNorm running stats changed")

    model.eval()
    with torch.inference_mode(): reference=model(x)
    checkpoint=OUT/"sanity_checkpoint.pt"
    torch.save({"state_dict":model.state_dict(),"labels":labels,"architecture":"mobilenet_v3_small","input_size":[224,224],"preprocessing":"imagenet_resize_center_crop"},checkpoint)
    restored=build_model("mobilenet_v3_small",25,pretrained=False).eval()
    payload=torch.load(checkpoint,map_location="cpu",weights_only=False); restored.load_state_dict(payload["state_dict"])
    with torch.inference_mode(): roundtrip=restored(x)
    if not torch.allclose(reference,roundtrip,atol=1e-6): raise AssertionError("Checkpoint restoration changed model logits")
    metrics=classification_report([0,1,2],[0,2,2],labels)
    if metrics["confusion_matrix"][1][2]!=1 or metrics["per_class"][3]["support"]!=0: raise AssertionError("Metric calculation smoke check failed")
    result={"train_only_samples":len(samples),"stage_a_loss":stage_a_loss,"stage_b_loss":float(loss_b.detach()),
            "output_shape":list(logits_b.shape),"stage_a_head_updated":True,"stage_a_backbone_frozen":True,
            "stage_b_selected_backbone_updated":True,"batchnorm_running_stats_frozen":True,"checkpoint_saved_and_restored":True,
            "restored_logits_match":True,"metric_smoke_test":True,"elapsed_seconds":time.perf_counter()-start,
            "test_data_opened":False,"checkpoint_path":str(checkpoint)}
    (OUT/"sanity_check.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))

if __name__=="__main__": main()
