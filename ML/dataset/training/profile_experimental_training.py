"""Low-memory CPU-only training throughput profile; reads train manifest only."""
import json
import os
import threading
import time
from pathlib import Path

import psutil
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from agri_data import ManifestDataset, normalize_batch
from model_factory import build_model


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ML" / "dataset" / "processed" / "experimental_v1"
OUT = ROOT / "ML" / "dataset" / "models" / "experimental_v1"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    process = psutil.Process(os.getpid())
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    system = psutil.virtual_memory()
    if system.available < 1.25 * 1024**3:
        raise RuntimeError(f"Refusing profile with <1.25 GiB available RAM: {system.available/1024**3:.2f} GiB")
    mapping_path = DATA / "label_mapping.json"
    manifest = DATA / "training_manifest.csv"
    ds = ManifestDataset(manifest, mapping_path, size=(224, 224), training=True, seed=42,
                         augmentation={"horizontal_flip_probability": .5, "rotation_degrees": 10,
                                       "brightness_range": [.92, 1.08], "contrast_range": [.92, 1.08]})
    n = len(ds)
    # Deterministic spread over the train rows; no validation/test row is opened.
    indices = [round(i * (n - 1) / 63) for i in range(64)]
    loader_profile = DataLoader(Subset(ds, indices), batch_size=4, shuffle=False, num_workers=0)
    cpu_samples, rss_samples = [], []
    stop = threading.Event()

    def monitor():
        while not stop.wait(.5):
            cpu_samples.append(process.cpu_percent(interval=None))
            rss_samples.append(process.memory_info().rss)

    monitor_thread = threading.Thread(target=monitor, daemon=True)
    process.cpu_percent(interval=None)
    monitor_thread.start()
    data_times = []
    it = iter(loader_profile)
    for _ in range(16):
        t = time.perf_counter()
        try:
            batch = next(it)
        except StopIteration:
            break
        data_times.append(time.perf_counter() - t)
        del batch

    model = build_model("mobilenet_v3_small", 25, pretrained=True)
    model.train()
    for p in model.features.parameters():
        p.requires_grad = False
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=3e-4)
    loss_fn = nn.CrossEntropyLoss()

    def train_steps(batch_size, steps, unfreeze_last=0):
        if unfreeze_last:
            for block in list(model.features.children())[-unfreeze_last:]:
                for p in block.parameters():
                    p.requires_grad = True
            optimizer.param_groups.clear()
            optimizer.add_param_group({"params": [p for p in model.features.parameters() if p.requires_grad], "lr": 3e-5})
            optimizer.add_param_group({"params": list(model.classifier.parameters()), "lr": 3e-4})
        model.train()
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        probe_ds = ManifestDataset(manifest, mapping_path, size=(224, 224), training=True, seed=42)
        probe_loader = DataLoader(Subset(probe_ds, indices), batch_size=batch_size, shuffle=False, num_workers=0)
        durations, losses = [], []
        for step, sample in enumerate(probe_loader):
            if step >= steps:
                break
            t = time.perf_counter()
            x = normalize_batch(sample["image"].numpy()).transpose(0, 3, 1, 2).copy()
            x = torch.from_numpy(x).float()
            y = sample["label_id"].long()
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss during profile")
            loss.backward()
            optimizer.step()
            durations.append(time.perf_counter() - t)
            losses.append(float(loss.detach()))
        return {"batch_size": batch_size, "steps": len(durations), "seconds_per_step": sum(durations)/max(len(durations),1),
                "images_per_second": batch_size/(sum(durations)/max(len(durations),1)), "losses": losses,
                "estimated_full_train_epoch_hours": (n/batch_size)*(sum(durations)/max(len(durations),1))/3600}

    try:
        stage_a = train_steps(4, 6)
        stage_b = train_steps(2, 3, unfreeze_last=4)
    finally:
        stop.set()
        monitor_thread.join(timeout=2)
    duration = sum(data_times) + 1e-9
    result = {
        "profile_scope": "training_manifest_only; 64 deterministic sample rows; no validation or test data opened",
        "hardware": {"cpu_logical": psutil.cpu_count(logical=True), "cpu_physical": psutil.cpu_count(logical=False),
                     "ram_total_gib": system.total/1024**3, "ram_available_at_start_gib": system.available/1024**3,
                     "cuda_available": torch.cuda.is_available(), "torch_threads": torch.get_num_threads(), "workers": 0},
        "data_loading": {"batches": len(data_times), "batch_size": 4, "mean_seconds_per_batch": sum(data_times)/max(len(data_times),1),
                         "images_per_second": 4/(sum(data_times)/max(len(data_times),1)), "timed_seconds": duration},
        "stage_a_head_training": stage_a, "stage_b_partial_finetune": stage_b,
        "process_cpu_percent_samples": cpu_samples, "process_cpu_percent_mean": sum(cpu_samples)/max(len(cpu_samples),1),
        "process_peak_rss_gib": max(rss_samples, default=process.memory_info().rss)/1024**3,
        "available_ram_at_end_gib": psutil.virtual_memory().available/1024**3,
        "note": "Short-run throughput estimates are noisy; full epochs include the complete 16,616-image training split and validation pass. Profile optimizer updates were discarded and no checkpoint was saved."
    }
    path = OUT / "hardware_profile.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"profile_path": str(path), "data_loading": result["data_loading"],
                      "stage_a": stage_a, "stage_b": stage_b, "process_peak_rss_gib": result["process_peak_rss_gib"],
                      "available_ram_at_end_gib": result["available_ram_at_end_gib"]}, indent=2))


if __name__ == "__main__":
    main()
