import csv
import json
import random
import time

from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageOps

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "processed"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
FREEZE_EPOCHS = 2
PATIENCE = 4

HEAD_LR = 0.0003
BACKBONE_LR = 0.00003

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.set_num_threads(4)

print("\n========== AGRIGUARD PEST TRAINING ==========")
print(f"Device: {DEVICE}")


# ==================================================
# LOAD CLASS MAPPING
# ==================================================

with (DATA_DIR / "class_mapping.json").open(encoding="utf-8") as file:
    label_to_id = json.load(file)

NUM_CLASSES = len(label_to_id)

assert sorted(label_to_id.values()) == list(range(NUM_CLASSES)), "Invalid class mapping"

class_names = [
    label for label, class_id in sorted(label_to_id.items(), key=lambda item: item[1])
]

print(f"Number of classes: {NUM_CLASSES}")

for index, name in enumerate(class_names):
    print(f"{index}: {name}")


# ==================================================
# LOAD MANIFESTS
# ==================================================


def load_manifest(filename):

    with (DATA_DIR / filename).open(encoding="utf-8-sig") as file:

        return list(csv.DictReader(file))


train_records = load_manifest("train.csv")
val_records = load_manifest("val.csv")
test_records = load_manifest("test.csv")

print("\nDataset sizes:")
print(f"Training: {len(train_records)}")
print(f"Validation: {len(val_records)}")
print(f"Testing: {len(test_records)}")


# ==================================================
# PRE-TRAINING VERIFICATION
# ==================================================

print("\n========== VERIFYING DATASET ==========")

group_splits = defaultdict(set)
hash_splits = defaultdict(set)
path_splits = defaultdict(set)

for split, records in [
    ("train", train_records),
    ("val", val_records),
    ("test", test_records),
]:

    present_classes = set()

    for record in records:

        path = Path(record["image_path"])

        if not path.is_file():
            raise FileNotFoundError(path)

        class_id = int(record["class_id"])

        assert label_to_id[record["label"]] == class_id
        assert record["split"] == split

        present_classes.add(class_id)

        group_splits[record["group_id"]].add(split)
        hash_splits[record["sha256"]].add(split)
        path_splits[str(path.resolve())].add(split)

    assert present_classes == set(range(NUM_CLASSES)), f"Missing classes in {split}"

assert all(
    len(splits) == 1 for splits in group_splits.values()
), "Visual group leakage detected"

assert all(
    len(splits) == 1 for splits in hash_splits.values()
), "Exact duplicate leakage detected"

assert all(
    len(splits) == 1 for splits in path_splits.values()
), "Image path leakage detected"

print("Manifest leakage checks passed.")
print("All classes present in all partitions.")


# ==================================================
# IMAGE TRANSFORMATIONS
# ==================================================

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.80, 1.0), ratio=(0.90, 1.10)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(
            brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02
        ),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)

eval_transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)


# ==================================================
# CUSTOM DATASET
# ==================================================


class PestDataset(Dataset):

    def __init__(self, records, transform):

        self.records = records
        self.transform = transform

    def __len__(self):

        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        with Image.open(record["image_path"]) as image:

            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")

            image = self.transform(image)

        label = int(record["class_id"])

        return image, label


train_dataset = PestDataset(train_records, train_transform)

val_dataset = PestDataset(val_records, eval_transform)

test_dataset = PestDataset(test_records, eval_transform)


# ==================================================
# DATA LOADERS
# ==================================================

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=generator,
)

val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)

test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)


# ==================================================
# CLASS WEIGHTS
# ==================================================

counts = Counter(int(record["class_id"]) for record in train_records)

class_weights = np.array(
    [1.0 / np.sqrt(counts[index]) for index in range(NUM_CLASSES)], dtype=np.float32
)

class_weights /= class_weights.mean()

class_weights = np.clip(class_weights, 0.35, 3.0)

print("\n========== CLASS WEIGHTS ==========")

for index, name in enumerate(class_names):

    print(
        f"{name}: " f"{counts[index]} images | " f"Weight: {class_weights[index]:.4f}"
    )

weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=DEVICE)

criterion = nn.CrossEntropyLoss(weight=weights_tensor)


# ==================================================
# BUILD MOBILENETV3-SMALL
# ==================================================

print("\nLoading pretrained MobileNetV3-Small...")

model = models.mobilenet_v3_small(
    weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
)

in_features = model.classifier[-1].in_features

model.classifier[-1] = nn.Linear(in_features, NUM_CLASSES)

# Freeze pretrained feature extractor initially.
for parameter in model.features.parameters():

    parameter.requires_grad = False

model = model.to(DEVICE)

optimizer = torch.optim.AdamW(
    model.classifier.parameters(), lr=HEAD_LR, weight_decay=0.0001
)


# ==================================================
# CLASSIFICATION METRICS
# ==================================================


def calculate_metrics(targets, predictions):

    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    for actual, predicted in zip(targets, predictions):

        matrix[actual, predicted] += 1

    total = int(matrix.sum())

    accuracy = float(np.trace(matrix) / total) if total else 0.0

    per_class = {}

    f1_scores = []
    recalls = []

    for index, name in enumerate(class_names):

        tp = int(matrix[index, index])

        support = int(matrix[index, :].sum())

        predicted_count = int(matrix[:, index].sum())

        precision = tp / predicted_count if predicted_count else 0.0

        recall = tp / support if support else 0.0

        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )

        f1_scores.append(f1)
        recalls.append(recall)

        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "correct": tp,
        }

    return {
        "accuracy": accuracy,
        "macro_f1": float(np.mean(f1_scores)),
        "balanced_accuracy": float(np.mean(recalls)),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "class_names": class_names,
    }


# ==================================================
# TRAIN ONE EPOCH
# ==================================================


def train_one_epoch(epoch):

    model.train()

    # Keep frozen feature blocks in evaluation mode.
    for block in model.features:

        if not any(parameter.requires_grad for parameter in block.parameters()):

            block.eval()

    total_loss = 0.0
    loss_weight = 0.0
    correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(train_loader, start=1):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        optimizer.step()

        batch_weight = weights_tensor[labels].sum().item()

        total_loss += loss.item() * batch_weight
        loss_weight += batch_weight

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()

        total += labels.size(0)

        if batch_index % 10 == 0 or batch_index == len(train_loader):

            print(
                f"Epoch {epoch} | "
                f"Batch {batch_index}/{len(train_loader)} | "
                f"Loss: {loss.item():.4f}"
            )

    return (total_loss / loss_weight, correct / total)


# ==================================================
# EVALUATION
# ==================================================


@torch.inference_mode()
def evaluate(loader):

    model.eval()

    total_loss = 0.0
    total = 0

    targets = []
    predictions = []

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        loss = nn.functional.cross_entropy(outputs, labels, reduction="sum")

        predicted = outputs.argmax(dim=1)

        total_loss += loss.item()
        total += labels.size(0)

        targets.extend(labels.cpu().tolist())

        predictions.extend(predicted.cpu().tolist())

    metrics = calculate_metrics(targets, predictions)

    metrics["loss"] = total_loss / total

    return metrics


# ==================================================
# CHECKPOINT SAVING
# ==================================================


def save_checkpoint(filename, epoch, validation_metrics):

    checkpoint = {
        "architecture": "mobilenet_v3_small",
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "class_mapping": label_to_id,
        "class_names": class_names,
        "num_classes": NUM_CLASSES,
        "image_size": IMAGE_SIZE,
        "resize": [IMAGE_SIZE, IMAGE_SIZE],
        "mean": MEAN,
        "std": STD,
        "validation_metrics": validation_metrics,
    }

    torch.save(checkpoint, MODEL_DIR / filename)


# ==================================================
# TRAINING LOOP
# ==================================================

history = []

best_f1 = -1.0
best_epoch = 0
epochs_without_improvement = 0

start_time = time.time()

print("\n========== TRAINING STARTED ==========\n")

for epoch in range(1, EPOCHS + 1):

    epoch_start = time.time()

    # Begin partial fine-tuning after frozen stage.
    if epoch == FREEZE_EPOCHS + 1:

        print("\n========== FINE-TUNING STAGE ==========")

        for block in model.features[-4:]:

            for parameter in block.parameters():

                parameter.requires_grad = True

        backbone_parameters = [
            parameter
            for parameter in model.features.parameters()
            if parameter.requires_grad
        ]

        optimizer = torch.optim.AdamW(
            [
                {"params": model.classifier.parameters(), "lr": HEAD_LR},
                {"params": backbone_parameters, "lr": BACKBONE_LR},
            ],
            weight_decay=0.0001,
        )

        epochs_without_improvement = 0

        print("Final four feature blocks unfrozen.")

    train_loss, train_accuracy = train_one_epoch(epoch)

    val_metrics = evaluate(val_loader)

    duration = time.time() - epoch_start

    history.append(
        {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "duration_seconds": duration,
        }
    )

    print("\n----------------------------------------")
    print(f"Epoch: {epoch}/{EPOCHS}")
    print(f"Train loss: {train_loss:.4f}")
    print(f"Train accuracy: {train_accuracy:.2%}")
    print(f"Validation loss: {val_metrics['loss']:.4f}")

    print(f"Validation accuracy: " f"{val_metrics['accuracy']:.2%}")

    print(f"Validation macro F1: " f"{val_metrics['macro_f1']:.4f}")

    print(f"Validation balanced accuracy: " f"{val_metrics['balanced_accuracy']:.2%}")

    print(f"Epoch duration: {duration / 60:.2f} minutes")
    print("----------------------------------------")

    save_checkpoint("latest.pt", epoch, val_metrics)

    if val_metrics["macro_f1"] > best_f1:

        best_f1 = val_metrics["macro_f1"]

        best_epoch = epoch

        epochs_without_improvement = 0

        save_checkpoint("best.pt", epoch, val_metrics)

        print("New best model saved.")

    else:

        epochs_without_improvement += 1

    # Save training history after every epoch.
    with (MODEL_DIR / "training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(file, fieldnames=list(history[0].keys()))

        writer.writeheader()
        writer.writerows(history)

    if epoch > FREEZE_EPOCHS and epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping triggered.")

        break


# ==================================================
# LOAD BEST MODEL
# ==================================================

print("\n========== LOADING BEST MODEL ==========")

checkpoint = torch.load(MODEL_DIR / "best.pt", map_location=DEVICE, weights_only=True)

model.load_state_dict(checkpoint["model_state_dict"])

print(f"Best epoch: {best_epoch}")
print(f"Best validation macro F1: {best_f1:.4f}")


# ==================================================
# FINAL TEST EVALUATION
# ==================================================

print("\n========== FINAL TEST EVALUATION ==========")

test_metrics = evaluate(test_loader)

# Source-specific metrics help identify domain shift.
test_metrics["per_source"] = {}

for source in sorted({record["source"] for record in test_records}):

    source_records = [record for record in test_records if record["source"] == source]

    source_loader = DataLoader(
        PestDataset(source_records, eval_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    source_metrics = evaluate(source_loader)

    test_metrics["per_source"][source] = {
        "accuracy": source_metrics["accuracy"],
        "support": len(source_records),
        "per_class": source_metrics["per_class"],
    }

print(f"Test accuracy: {test_metrics['accuracy']:.2%}")

print(f"Test macro F1: " f"{test_metrics['macro_f1']:.4f}")

print(f"Balanced accuracy: " f"{test_metrics['balanced_accuracy']:.2%}")

print("\n========== PER-CLASS RESULTS ==========")

for name, metrics in test_metrics["per_class"].items():

    print(f"\n{name}")

    print(f"Precision: {metrics['precision']:.2%}")
    print(f"Recall: {metrics['recall']:.2%}")
    print(f"F1: {metrics['f1']:.4f}")
    print(f"Test images: {metrics['support']}")
    print(f"Correct: {metrics['correct']}")

print("\n========== SOURCE RESULTS ==========")

for source, metrics in test_metrics["per_source"].items():

    print(
        f"{source}: "
        f"{metrics['accuracy']:.2%} accuracy "
        f"({metrics['support']} images)"
    )


# ==================================================
# SAVE FINAL ARTIFACTS
# ==================================================

elapsed = time.time() - start_time

test_metrics["best_epoch"] = best_epoch

test_metrics["best_validation_macro_f1"] = best_f1

test_metrics["training_duration_seconds"] = elapsed

with (MODEL_DIR / "test_metrics.json").open("w", encoding="utf-8") as file:

    json.dump(test_metrics, file, indent=4)

with (MODEL_DIR / "class_mapping.json").open("w", encoding="utf-8") as file:

    json.dump(label_to_id, file, indent=4)

print("\n========== TRAINING COMPLETE ==========")

print(f"Best epoch: {best_epoch}")
print(f"Training time: {elapsed / 60:.2f} minutes")
print(f"Best model: {MODEL_DIR / 'best.pt'}")
print(f"Latest model: {MODEL_DIR / 'latest.pt'}")
print(f"Results: {MODEL_DIR / 'test_metrics.json'}")

print("\nAgriGuard pest classifier training finished.")
