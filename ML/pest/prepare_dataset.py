import csv
import json
import hashlib
import random

from pathlib import Path
from collections import Counter, defaultdict

from PIL import Image, ImageOps
import imagehash

# ==================================================
# CONFIGURATION
# ==================================================

ICAR_ROOT = Path(r"datasets\Icar\Rice_and_Maize_Dataset")

IP102_ROOT = Path(r"datasets\IPest\ip102_v1.1")

OUTPUT_DIR = Path(__file__).resolve().parent / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
random.seed(SEED)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

PHASH_THRESHOLD = 4

# Limit the dominant IP102 aphid training class.
MAX_IP102_APHID_TRAIN = 1000


# ==================================================
# CLASS MAPPINGS
# ==================================================

ICAR_MAPPING = {
    ("Maize", "01_aphid"): "Maize - Aphids",
    ("Maize", "02_fall_armyworm"): "Maize - Fall Armyworm",
    ("Maize", "03_FAW_symptoms"): "Maize - Fall Armyworm",
    ("Rice", "05_Leaf_folder"): "Rice - Leaf Folder",
    ("Rice", "06_Rice_skipper"): "Rice - Rice Skipper",
    ("Rice", "07_White_stem_borer"): "Rice - White Stem Borer",
    ("Rice", "08_Yellow_stem_borer"): "Rice - Yellow Stem Borer",
}

# Zero-based IP102 annotation IDs.
# These mappings are provisional for experimental training.

IP102_MAPPING = {
    0: "Rice - Leaf Folder",
    4: "Rice - Yellow Stem Borer",
    24: "Maize - Aphids",
}

LABELS = sorted(set(ICAR_MAPPING.values()))

LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}

records = []
excluded = []


# ==================================================
# LOAD ICAR DATASET
# ==================================================

print("\n========== LOADING ICAR ==========\n")

for (crop, folder), label in ICAR_MAPPING.items():

    directory = ICAR_ROOT / crop / "Insect-pests" / folder

    if not directory.is_dir():
        raise FileNotFoundError(directory)

    count = 0

    for path in sorted(directory.rglob("*")):

        if not path.is_file():
            continue

        if path.suffix.lower() not in EXTENSIONS:
            continue

        records.append(
            {
                "image_path": str(path.resolve()),
                "crop": crop,
                "label": label,
                "source": "ICAR",
                "original_split": "",
            }
        )

        count += 1

    print(f"{label} | {folder}: {count}")

print(f"\nICAR records: {len(records)}")


# ==================================================
# LOAD IP102 DATASET
# ==================================================

print("\n========== LOADING IP102 ==========\n")

image_directory = IP102_ROOT / "images"

if not image_directory.is_dir():
    raise FileNotFoundError(image_directory)

image_lookup = {}

for path in image_directory.rglob("*"):

    if path.is_file() and path.suffix.lower() in EXTENSIONS:

        if path.name in image_lookup:
            raise ValueError(f"Duplicate IP102 filename: {path.name}")

        image_lookup[path.name] = path

ip102_count = 0

for split in ["train", "val", "test"]:

    annotation_file = IP102_ROOT / f"{split}.txt"

    if not annotation_file.is_file():
        raise FileNotFoundError(annotation_file)

    for line in annotation_file.read_text(encoding="utf-8-sig").splitlines():

        if not line.strip():
            continue

        filename, class_id = line.split()
        class_id = int(class_id)

        if class_id not in IP102_MAPPING:
            continue

        path = image_lookup.get(filename)

        if path is None:
            raise FileNotFoundError(filename)

        label = IP102_MAPPING[class_id]
        crop = label.split(" - ")[0]

        records.append(
            {
                "image_path": str(path.resolve()),
                "crop": crop,
                "label": label,
                "source": "IP102",
                "original_split": split,
            }
        )

        ip102_count += 1

print(f"IP102 records: {ip102_count}")
print(f"Combined records: {len(records)}")


# ==================================================
# IMAGE VALIDATION AND HASHING
# ==================================================

print("\n========== VALIDATING IMAGES ==========\n")

valid_records = []

for index, record in enumerate(records, start=1):

    path = Path(record["image_path"])

    try:

        with Image.open(path) as image:

            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")

            if min(image.size) < 32:
                raise ValueError("Image too small")

            record["phash"] = int(str(imagehash.phash(image)), 16)

        record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

        valid_records.append(record)

    except Exception as error:

        excluded.append({**record, "reason": f"Invalid image: {error}"})

    if index % 500 == 0:
        print(f"Processed {index}/{len(records)}")

print(f"Valid images: {len(valid_records)}")


# ==================================================
# EXACT DUPLICATE REMOVAL
# ==================================================

print("\n========== EXACT DEDUPLICATION ==========\n")

hash_groups = defaultdict(list)

for record in valid_records:
    hash_groups[record["sha256"]].append(record)

unique_records = []

split_priority = {
    "test": 0,
    "val": 1,
    "train": 2,
    "": 3,
}

for group in hash_groups.values():

    labels = {record["label"] for record in group}

    if len(labels) > 1:

        for record in group:
            excluded.append({**record, "reason": "Conflicting exact duplicate"})

        continue

    # Preserve official held-out images preferentially.
    group.sort(
        key=lambda record: (
            split_priority[record["original_split"]],
            record["image_path"],
        )
    )

    unique_records.append(group[0])

    for record in group[1:]:

        excluded.append({**record, "reason": "Exact duplicate"})

print(f"Exact-unique images: {len(unique_records)}")


# ==================================================
# GROUP POTENTIAL VISUAL DUPLICATES
# ==================================================

print("\n========== VISUAL DUPLICATE CHECK ==========\n")

n = len(unique_records)

parents = list(range(n))


def find(index):

    while parents[index] != index:

        parents[index] = parents[parents[index]]
        index = parents[index]

    return index


def union(first, second):

    root_a = find(first)
    root_b = find(second)

    if root_a != root_b:
        parents[root_b] = root_a


hashes = [record["phash"] for record in unique_records]

similar_pairs = 0

for i in range(n):

    for j in range(i + 1, n):

        distance = (hashes[i] ^ hashes[j]).bit_count()

        if distance <= PHASH_THRESHOLD:

            union(i, j)
            similar_pairs += 1

    if (i + 1) % 500 == 0:
        print(f"Compared {i + 1}/{n}")

visual_groups = defaultdict(list)

for index, record in enumerate(unique_records):

    visual_groups[find(index)].append(record)

print(f"Potential visual duplicate pairs: {similar_pairs}")
print(f"Visual groups: {len(visual_groups)}")


# ==================================================
# LEAKAGE-AWARE DATASET SPLITTING
# ==================================================

print("\n========== CREATING SPLITS ==========\n")

assigned_records = []
unassigned_groups = defaultdict(list)

for group_id, group in visual_groups.items():

    labels = {record["label"] for record in group}

    if len(labels) > 1:

        for record in group:

            excluded.append(
                {**record, "reason": "Potential cross-label visual duplicate"}
            )

        continue

    official_splits = {
        record["original_split"] for record in group if record["original_split"]
    }

    if official_splits:

        selected_split = min(official_splits, key=lambda split: split_priority[split])

        for record in group:

            # Do not move official IP102 images
            # between its original partitions.
            if record["original_split"] and record["original_split"] != selected_split:

                excluded.append({**record, "reason": "Cross-split visual duplicate"})

                continue

            record["split"] = selected_split
            record["group_id"] = group_id

            assigned_records.append(record)

    else:

        label = group[0]["label"]

        unassigned_groups[label].append((group_id, group))


# Split remaining ICAR-only groups by class.
for label, groups in unassigned_groups.items():

    random.shuffle(groups)

    total = sum(len(group) for _, group in groups)

    val_target = max(1, round(total * 0.10))
    test_target = max(1, round(total * 0.10))

    split_counts = Counter()

    for index, (group_id, group) in enumerate(groups):

        remaining = len(groups) - index

        if remaining == 1 and split_counts["train"] == 0:
            split = "train"

        elif split_counts["test"] < test_target:
            split = "test"

        elif split_counts["val"] < val_target:
            split = "val"

        else:
            split = "train"

        for record in group:

            record["split"] = split
            record["group_id"] = group_id

            assigned_records.append(record)

        split_counts[split] += len(group)


# ==================================================
# CONTROL APHID CLASS IMBALANCE
# ==================================================

aphid_train = [
    record
    for record in assigned_records
    if record["label"] == "Maize - Aphids"
    and record["source"] == "IP102"
    and record["split"] == "train"
]

if len(aphid_train) > MAX_IP102_APHID_TRAIN:

    random.shuffle(aphid_train)

    removed_paths = {
        record["image_path"] for record in aphid_train[MAX_IP102_APHID_TRAIN:]
    }

    retained = []

    for record in assigned_records:

        if record["image_path"] in removed_paths:

            excluded.append({**record, "reason": "Aphid training class cap"})

        else:
            retained.append(record)

    assigned_records = retained


# ==================================================
# FINAL MANIFEST
# ==================================================

for record in assigned_records:

    record["class_id"] = LABEL_TO_ID[record["label"]]

FIELDS = [
    "image_path",
    "crop",
    "label",
    "class_id",
    "source",
    "original_split",
    "split",
    "group_id",
    "sha256",
    "phash",
]


def save_csv(filename, rows, fields):

    path = OUTPUT_DIR / filename

    with path.open("w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")

        writer.writeheader()
        writer.writerows(rows)


save_csv("pest_manifest.csv", assigned_records, FIELDS)

for split in ["train", "val", "test"]:

    save_csv(
        f"{split}.csv",
        [record for record in assigned_records if record["split"] == split],
        FIELDS,
    )

save_csv("excluded.csv", excluded, FIELDS + ["reason"])

with (OUTPUT_DIR / "class_mapping.json").open("w", encoding="utf-8") as file:

    json.dump(LABEL_TO_ID, file, indent=4)


# ==================================================
# FINAL VERIFICATION
# ==================================================

print("\n========== FINAL CLASS DISTRIBUTION ==========\n")

distribution = Counter(
    (record["label"], record["split"]) for record in assigned_records
)

for label in LABELS:

    train = distribution[(label, "train")]
    val = distribution[(label, "val")]
    test = distribution[(label, "test")]

    print(label)
    print(f"  Train: {train}")
    print(f"  Validation: {val}")
    print(f"  Test: {test}")
    print(f"  Total: {train + val + test}\n")

group_splits = defaultdict(set)

for record in assigned_records:

    group_splits[record["group_id"]].add(record["split"])

leaking_groups = sum(len(splits) > 1 for splits in group_splits.values())

print("========== DATASET SUMMARY ==========\n")

print(f"Original records: {len(records)}")
print(f"Final records: {len(assigned_records)}")
print(f"Excluded records: {len(excluded)}")
print(f"Total classes: {len(LABELS)}")
print(f"Cross-split visual groups: {leaking_groups}")

for split in ["train", "val", "test"]:

    count = sum(record["split"] == split for record in assigned_records)

    print(f"{split}: {count}")

print("\n========== EXCLUSION REASONS ==========\n")

for reason, count in Counter(record["reason"] for record in excluded).most_common():

    print(f"{reason}: {count}")

missing_coverage = [
    (label, split)
    for label in LABELS
    for split in ["train", "val", "test"]
    if distribution[(label, split)] == 0
]

if missing_coverage:

    print("\nWARNING: Missing class coverage:")

    for label, split in missing_coverage:
        print(f"{label}: {split}")

assert leaking_groups == 0, "Visual group leakage detected"

assert len(assigned_records) + len(excluded) == len(
    records
), "Record accounting mismatch"

print("\n========== PREPARATION COMPLETE ==========")

print(f"Output directory: {OUTPUT_DIR}")
print("No original dataset images were modified or deleted.")
