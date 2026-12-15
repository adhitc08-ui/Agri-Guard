"""Two-stage, resumable CPU/GPU training for the AgriGuard experimental baseline."""
import argparse
import csv
import hashlib
import html
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np


def _config_defaults(path):
    if not path:
        path = Path(__file__).resolve().with_name("experimental_training_config.json")
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def build_class_weights(labels, train_rows, cap=3.0):
    """Clipped square-root inverse-frequency weights; labels/counts come from train only."""
    counts = np.array([sum(r["label"] == label for r in train_rows) for label in labels], dtype=np.float64)
    if (counts == 0).any():
        missing = [labels[i] for i, c in enumerate(counts) if c == 0]
        raise ValueError(f"Training manifest lacks mapped classes: {missing}")
    weights = np.minimum(np.sqrt(counts.max() / counts), cap)
    weights /= weights.mean()
    if weights.max() > cap:
        weights *= cap / weights.max()
    return counts.astype(int), weights.astype(np.float32)


def atomic_torch_save(torch, obj, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, temporary)
    os.replace(temporary, path)


def main():
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", default=None)
    known, _ = bootstrap.parse_known_args()
    defaults = _config_defaults(known.config)
    parser = argparse.ArgumentParser(description="Train AgriGuard experimental_v1 baseline (no production claims)")
    parser.add_argument("--config", default=known.config)
    parser.add_argument("--manifest", default=defaults.get("manifest", "ML/dataset/processed/experimental_v1/training_manifest.csv"))
    parser.add_argument("--validation-manifest", default=defaults.get("validation_manifest", "ML/dataset/processed/experimental_v1/validation_manifest.csv"))
    parser.add_argument("--mapping", default=defaults.get("mapping", "ML/dataset/processed/experimental_v1/label_mapping.json"))
    parser.add_argument("--architecture", choices=["mobilenet_v3_small"], default=defaults.get("architecture", "mobilenet_v3_small"))
    parser.add_argument("--input-size", type=int, default=defaults.get("input_size", 224))
    parser.add_argument("--epochs", type=int, default=defaults.get("epochs", 30))
    parser.add_argument("--stage-a-epochs", type=int, default=defaults.get("stage_a_epochs", 2))
    parser.add_argument("--batch-size", type=int, default=defaults.get("batch_size", 8))
    parser.add_argument("--lr", type=float, default=defaults.get("learning_rate", 0.0003))
    parser.add_argument("--backbone-lr", type=float, default=defaults.get("backbone_learning_rate", 0.00003))
    parser.add_argument("--seed", type=int, default=defaults.get("seed", 42))
    parser.add_argument("--workers", type=int, default=defaults.get("num_workers", 0))
    parser.add_argument("--torch-threads", type=int, default=defaults.get("torch_threads", 2))
    parser.add_argument("--early-stopping-patience", type=int, default=defaults.get("early_stopping_patience", 5))
    parser.add_argument("--scheduler-patience", type=int, default=defaults.get("scheduler_patience", 2))
    parser.add_argument("--output", default=defaults.get("output", "ML/dataset/models/experimental_v1"))
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=defaults.get("pretrained", True))
    parser.add_argument("--resume", action="store_true", help="Resume from the latest epoch checkpoint in output")
    parser.add_argument("--allow-experimental-training", action="store_true", help="Explicit authorization gate")
    args = parser.parse_args()
    if not args.allow_experimental_training:
        parser.error("training is blocked until explicitly approved; pass --allow-experimental-training")
    if args.input_size < 32 or args.epochs < 1 or args.batch_size < 1 or args.stage_a_epochs < 1 or args.torch_threads < 1 or args.workers < 0:
        parser.error("invalid input size, epochs, stage-A epochs, batch size or worker/thread count")

    import psutil
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from agri_data import ManifestDataset, normalize_batch
    from model_factory import build_model
    from evaluation_metrics import classification_report, grouped_reports

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(args.torch_threads)
    try: torch.set_num_interop_threads(1)
    except RuntimeError: pass
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    try: torch.use_deterministic_algorithms(True, warn_only=True)
    except (AttributeError, TypeError): pass
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output).resolve()
    if not out.is_absolute(): raise ValueError("Output path must resolve to an absolute path")
    out.mkdir(parents=True, exist_ok=True)
    latest_path, best_path = out / "latest.pt", out / "best.pt"
    history_path, log_path = out / "training_history.csv", out / "training.log"
    if not args.resume:
        generated_names=("latest.pt","best.pt","training_history.csv","training.log","training_config.json","run_config.json",
                         "label_mapping.json","environment.json","class_weights.json","loss_curves.svg","metric_curves.svg",
                         "best_validation.json","model_metadata.json")
        collisions = [name for name in generated_names if (out/name).exists()]
        if collisions: raise FileExistsError(f"Training artifacts already exist {collisions}; use --resume or a fresh output directory")
    elif not latest_path.is_file():
        raise FileNotFoundError(f"Cannot resume; latest checkpoint is absent: {latest_path}")

    mapping_path = Path(args.mapping)
    mapping = json.loads(mapping_path.read_text(encoding="utf-8")); labels = mapping["labels"]
    if len(labels) != 25 or len(set(labels)) != 25:
        raise ValueError(f"Expected exactly 25 unique labels; found {len(labels)}")
    size = (args.input_size, args.input_size)
    preprocessing = defaults.get("preprocessing", "imagenet_resize_center_crop")
    augmentation = defaults.get("augmentation", {})
    train_ds = ManifestDataset(args.manifest, mapping_path, size=size, training=True, seed=args.seed,
                               augmentation=augmentation, preprocessing=preprocessing)
    val_ds = ManifestDataset(args.validation_manifest, mapping_path, size=size, training=False,
                             preprocessing=preprocessing)
    if train_ds.labels != labels or val_ds.labels != labels:
        raise ValueError("Training/validation label encodings do not match the 25-class mapping")
    train_rows = train_ds.rows
    counts, weights = build_class_weights(labels, train_rows, cap=float(defaults.get("class_weight_cap", 3.0)))
    weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight_tensor)
    unsupported = [label for label in labels if not any(r["label"] == label for r in val_ds.rows)]
    supported = len(labels) - len(unsupported)
    cotton_unsupported = {"Cotton - Healthy", "Cotton - Bacterial Blight", "Cotton - Curl Virus"}
    if supported != 22 or set(unsupported) != cotton_unsupported:
        raise ValueError(f"Expected 22 validation-supported labels and 3 Cotton labels absent, got support={supported}, missing={unsupported}")

    loader_common = {"num_workers": args.workers, "pin_memory": device.type == "cuda"}
    generator = torch.Generator(); generator.manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=generator,
                              prefetch_factor=2 if args.workers else None, **loader_common)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            prefetch_factor=2 if args.workers else None, **loader_common)
    model = build_model(args.architecture, len(labels), pretrained=args.pretrained).to(device)
    weight_name = "MobileNet_V3_Small_Weights.DEFAULT (ImageNet1K_V1)" if args.pretrained else "None"

    def configure_stage(stage):
        for parameter in model.features.parameters(): parameter.requires_grad = False
        for parameter in model.classifier.parameters(): parameter.requires_grad = True
        if stage == "stage_b":
            for block in list(model.features.children())[-4:]:
                for parameter in block.parameters(): parameter.requires_grad = True
        # Keep all pretrained BatchNorm running means/variances fixed for small batches.
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
                for parameter in module.parameters(): parameter.requires_grad = False
        groups = []
        backbone = [p for p in model.features.parameters() if p.requires_grad]
        if backbone: groups.append({"params": backbone, "lr": args.backbone_lr, "group_name": "unfrozen_backbone"})
        groups.append({"params": [p for p in model.classifier.parameters() if p.requires_grad], "lr": args.lr, "group_name": "classifier"})
        optimizer = torch.optim.AdamW(groups, weight_decay=float(defaults.get("weight_decay", .01)))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=args.scheduler_patience, factor=.5)
        return optimizer, scheduler

    run_settings = {"architecture": args.architecture, "manifest": args.manifest, "validation_manifest": args.validation_manifest,
                    "mapping": args.mapping, "input_size": size, "preprocessing": preprocessing, "pretrained": args.pretrained,
                    "training_manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
                    "validation_manifest_sha256": hashlib.sha256(Path(args.validation_manifest).read_bytes()).hexdigest(),
                    "mapping_sha256": hashlib.sha256(mapping_path.read_bytes()).hexdigest(),
                    "pretrained_weights": weight_name, "batch_size": args.batch_size, "epochs": args.epochs,
                    "stage_a_epochs": args.stage_a_epochs, "head_lr": args.lr, "backbone_lr": args.backbone_lr,
                    "seed": args.seed, "num_workers": args.workers, "torch_threads": args.torch_threads,
                    "early_stopping_patience": args.early_stopping_patience, "scheduler_patience": args.scheduler_patience,
                    "class_weight_cap": float(defaults.get("class_weight_cap", 3.0)), "augmentation": augmentation,
                    "validation_selection_metric": "macro_f1_over_supported_validation_classes_only",
                    "validation_supported_classes": supported, "validation_unsupported_classes": unsupported,
                    "test_data_used_for_selection": False, "output": str(out)}
    config_signature = hashlib.sha256(json.dumps(run_settings, sort_keys=True).encode()).hexdigest()
    if args.resume:
        prior = torch.load(latest_path, map_location=device, weights_only=False)
        if prior.get("config_signature") != config_signature:
            raise ValueError("Resume config differs from latest checkpoint; use a new output folder for a new experiment")
    else:
        for name, src in (("label_mapping.json", mapping_path),):
            (out / name).write_bytes(src.read_bytes())
        (out / "training_config.json").write_text(json.dumps(run_settings, indent=2), encoding="utf-8")
        hardware = {"python": sys.version, "torch": torch.__version__, "device": str(device),
                    "cpu_logical": psutil.cpu_count(logical=True), "cpu_physical": psutil.cpu_count(logical=False),
                    "ram_total_bytes": psutil.virtual_memory().total, "ram_available_at_start_bytes": psutil.virtual_memory().available,
                    "disk_free_bytes": __import__("shutil").disk_usage(out).free,
                    "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
                    "cuda_available": torch.cuda.is_available(), "torchvision": __import__("torchvision").__version__}
        (out / "environment.json").write_text(json.dumps(hardware, indent=2), encoding="utf-8")
        (out / "class_weights.json").write_text(json.dumps({"source": "training_manifest_only", "counts": dict(zip(labels, counts.tolist())),
             "weights": dict(zip(labels, [float(x) for x in weights])), "method": "sqrt_inverse_frequency_clipped_then_mean_scaled",
             "maximum_weight": float(weights.max())}, indent=2), encoding="utf-8")

    def set_bn_eval():
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d): module.eval()

    def batch_xy(batch):
        x = normalize_batch(batch["image"].cpu().numpy()).transpose(0, 3, 1, 2).copy()
        return torch.from_numpy(x).float(), batch["label_id"].long()

    def evaluate():
        model.eval(); ys=[]; ps=[]; metadata=[]; losses=[]
        with torch.inference_mode():
            for batch in val_loader:
                x,y = batch_xy(batch); logits=model(x.to(device)); ydev=y.to(device)
                losses.append(float(loss_fn(logits,ydev).cpu()))
                ys.extend(y.tolist()); ps.extend(logits.argmax(1).cpu().tolist())
                metadata.extend({"source":s,"crop":c} for s,c in zip(batch["source"],batch["crop"]))
        report=classification_report(ys,ps,labels)
        report["by_source_and_crop"]=grouped_reports(ys,ps,metadata,labels)
        report["unsupported_validation_labels"]=[row["label"] for row in report["per_class"] if row["support"]==0]
        report["supported_validation_class_count"]=sum(row["support"]>0 for row in report["per_class"])
        report["macro_f1_scope"]="supported validation classes only; unsupported labels excluded from macro average"
        return float(np.mean(losses)), report

    def plot_history(records):
        if not records: return
        epochs=[int(r["epoch"]) for r in records]
        palette=["#1769aa","#d1495b","#2a9d8f","#f4a261"]
        for path, keys, ylabel in ((out/"loss_curves.svg",("train_loss","validation_loss"),"Loss"),
                                   (out/"metric_curves.svg",("train_macro_f1","validation_macro_f1","train_balanced_accuracy","validation_balanced_accuracy"),"Score")):
            series=[(key,[float(r[key]) for r in records]) for key in keys]
            all_values=[v for _,values in series for v in values]
            lo=min(all_values); hi=max(all_values); pad=max((hi-lo)*.08,.02); lo-=pad; hi+=pad
            width,height,left,right,top,bottom=900,500,78,24,48,72
            plot_w=width-left-right; plot_h=height-top-bottom
            x=lambda i: left+(0 if len(epochs)==1 else i*plot_w/(len(epochs)-1))
            y=lambda v: top+(hi-v)*plot_h/(hi-lo)
            chunks=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                    '<rect width="100%" height="100%" fill="white"/>',
                    f'<text x="{width/2}" y="25" text-anchor="middle" font-family="Arial" font-size="18">{html.escape(ylabel)} by epoch</text>']
            for tick in range(6):
                val=lo+(hi-lo)*tick/5; yy=y(val)
                chunks.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{width-right}" y2="{yy:.1f}" stroke="#dddddd"/>')
                chunks.append(f'<text x="{left-10}" y="{yy+4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{val:.3f}</text>')
            chunks += [f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#333"/>',
                       f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#333"/>',
                       f'<text x="{width/2}" y="{height-20}" text-anchor="middle" font-family="Arial" font-size="13">Epoch</text>']
            for j,(key,values) in enumerate(series):
                coords=" ".join(f"{x(i):.1f},{y(v):.1f}" for i,v in enumerate(values))
                chunks.append(f'<polyline points="{coords}" fill="none" stroke="{palette[j]}" stroke-width="2.5"/>')
                legend_x=left+j*190
                chunks.append(f'<line x1="{legend_x}" y1="{height-48}" x2="{legend_x+22}" y2="{height-48}" stroke="{palette[j]}" stroke-width="3"/>')
                chunks.append(f'<text x="{legend_x+28}" y="{height-44}" font-family="Arial" font-size="12">{html.escape(key.replace("_"," "))}</text>')
            chunks.append('</svg>')
            path.write_text("\n".join(chunks),encoding="utf-8")

    history=[]
    if args.resume and history_path.exists():
        with history_path.open(encoding="utf-8",newline="") as f: history=list(csv.DictReader(f))
    initial_stage = "stage_a"
    completed_epochs=0; stage_a_completed=0; stale=0; best_score=-1.; best_epoch=0; start_epoch=1
    if args.resume:
        initial_stage=prior["stage"]; completed_epochs=prior["completed_epochs"]; stage_a_completed=prior["stage_a_completed"]
        stale=prior["stale_epochs"]; best_score=prior["best_score"]; best_epoch=prior["best_epoch"]; start_epoch=prior["stage_epoch"]+1
    stage=initial_stage
    optimizer,scheduler=configure_stage(stage)
    if args.resume:
        optimizer.load_state_dict(prior["optimizer_state"]); scheduler.load_state_dict(prior["scheduler_state"])
        model.load_state_dict(prior["state_dict"])
    fieldnames=["epoch","stage","train_loss","validation_loss","train_macro_f1","validation_macro_f1","train_balanced_accuracy","validation_balanced_accuracy","validation_accuracy","validation_supported_classes","validation_unsupported_labels","head_learning_rate","backbone_learning_rate","epoch_seconds","process_rss_bytes","available_ram_bytes"]
    mode="a" if args.resume and history_path.exists() else "w"
    log_mode="a" if args.resume else "w"
    with log_path.open(log_mode,encoding="utf-8") as log, history_path.open(mode,encoding="utf-8",newline="") as hist:
        writer=csv.DictWriter(hist,fieldnames=fieldnames)
        if mode=="w": writer.writeheader(); hist.flush()
        def note(msg):
            stamp=time.strftime("%Y-%m-%d %H:%M:%S")
            line=f"[{stamp}] {msg}"
            print(line,flush=True); log.write(line+"\n"); log.flush()
        note(f"Starting/resuming {args.architecture} on {device}; pretrained={args.pretrained}; batch={args.batch_size}; workers={args.workers}; torch_threads={args.torch_threads}; RAM_available={psutil.virtual_memory().available/1024**3:.2f}GiB")
        note(f"Validation macro F1 includes {supported}/25 supported labels; unsupported: {', '.join(unsupported)}. Test manifest is not loaded.")
        plot_history(history)
        while completed_epochs < args.epochs:
            if stage=="stage_a" and stage_a_completed>=args.stage_a_epochs:
                stage="stage_b"; optimizer,scheduler=configure_stage(stage); start_epoch=1; stale=0
                note("Stage A complete; unfreezing final four MobileNet feature blocks for lower-LR fine-tuning. BatchNorm running statistics remain frozen.")
            if psutil.virtual_memory().available < 1.0*1024**3:
                note("Stopping safely before epoch: available RAM fell below 1 GiB. Resume with --resume after memory is available.")
                break
            model.train(); set_bn_eval(); train_y=[]; train_p=[]; train_losses=[]
            train_ds.set_epoch(completed_epochs+1)
            generator.manual_seed(args.seed+completed_epochs+1)
            start=time.perf_counter()
            for batch in train_loader:
                x,y=batch_xy(batch); x=x.to(device); ydev=y.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits=model(x); loss=loss_fn(logits,ydev)
                if not torch.isfinite(loss): raise FloatingPointError(f"Non-finite training loss at epoch {completed_epochs+1}")
                loss.backward()
                active_grads=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
                if not active_grads or not all(torch.isfinite(g).all() for g in active_grads):
                    raise FloatingPointError(f"Missing or non-finite gradient at epoch {completed_epochs+1}")
                optimizer.step()
                train_losses.append(float(loss.detach().cpu())); train_y.extend(y.tolist()); train_p.extend(logits.argmax(1).detach().cpu().tolist())
            train_report=classification_report(train_y,train_p,labels)
            validation_loss,val_report=evaluate()
            scheduler.step(val_report["macro_f1"])
            elapsed=time.perf_counter()-start
            completed_epochs+=1
            if stage=="stage_a": stage_a_completed+=1
            stage_epoch=stage_a_completed if stage=="stage_a" else completed_epochs-stage_a_completed
            lr_head=next(g["lr"] for g in optimizer.param_groups if g.get("group_name")=="classifier")
            lr_backbone=next((g["lr"] for g in optimizer.param_groups if g.get("group_name")=="unfrozen_backbone"),0.0)
            record={"epoch":completed_epochs,"stage":stage,"train_loss":float(np.mean(train_losses)),"validation_loss":validation_loss,
                    "train_macro_f1":train_report["macro_f1"],"validation_macro_f1":val_report["macro_f1"],
                    "train_balanced_accuracy":train_report["balanced_accuracy"],"validation_balanced_accuracy":val_report["balanced_accuracy"],
                    "validation_accuracy":val_report["accuracy"],"validation_supported_classes":supported,
                    "validation_unsupported_labels":";".join(unsupported),"head_learning_rate":lr_head,"backbone_learning_rate":lr_backbone,
                    "epoch_seconds":elapsed,"process_rss_bytes":psutil.Process().memory_info().rss,"available_ram_bytes":psutil.virtual_memory().available}
            writer.writerow(record); hist.flush(); history.append(record); plot_history(history)
            note(json.dumps({k:record[k] for k in ("epoch","stage","train_loss","validation_loss","train_macro_f1","validation_macro_f1","train_balanced_accuracy","validation_balanced_accuracy","head_learning_rate","backbone_learning_rate","epoch_seconds","available_ram_bytes")}))
            score=val_report["macro_f1"]
            improved=score>best_score
            if improved:
                best_score=score; best_epoch=completed_epochs; stale=0
                atomic_torch_save(torch,{"state_dict":model.state_dict(),"labels":labels,"architecture":args.architecture,"input_size":size,
                    "preprocessing":preprocessing,"seed":args.seed,"epoch":completed_epochs,"stage":stage,"validation":val_report,
                    "config_signature":config_signature,"run_settings":run_settings},best_path)
                (out/"best_validation.json").write_text(json.dumps(val_report,indent=2),encoding="utf-8")
            elif stage=="stage_b": stale+=1
            latest={"state_dict":model.state_dict(),"labels":labels,"architecture":args.architecture,"input_size":size,"preprocessing":preprocessing,
                    "seed":args.seed,"stage":stage,"stage_epoch":stage_epoch,"completed_epochs":completed_epochs,"stage_a_completed":stage_a_completed,
                    "stale_epochs":stale,"best_score":best_score,"best_epoch":best_epoch,"optimizer_state":optimizer.state_dict(),
                    "scheduler_state":scheduler.state_dict(),"config_signature":config_signature,"run_settings":run_settings,"history_record":record}
            atomic_torch_save(torch,latest,latest_path)
            if stage=="stage_b" and stale>=args.early_stopping_patience:
                note(f"Early stopping after {stale} validation macro-F1 epochs without improvement; best epoch={best_epoch}.")
                break
        (out/"model_metadata.json").write_text(json.dumps({"architecture":args.architecture,"num_classes":len(labels),
            "labels":labels,"pretrained_weights":weight_name,"best_epoch":best_epoch,"best_validation_macro_f1":best_score,
            "epochs_completed":completed_epochs,"final_stage":stage,"validation_metric_scope":"supported validation classes only (22); Cotton has support 0",
            "test_used_for_model_selection":False,"checkpoint":str(best_path),"hardware_profile":str(out/"hardware_profile.json")},indent=2),encoding="utf-8")
        note(f"Run finished/stopped after {completed_epochs} epochs; best validation macro F1={best_score:.5f} at epoch {best_epoch}; latest checkpoint is resumable.")


if __name__=="__main__": main()
