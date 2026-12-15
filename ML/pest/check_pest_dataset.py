from pathlib import Path
from collections import defaultdict, Counter
import hashlib

from PIL import Image, ImageOps
import imagehash

ROOT = Path(r"datasets\Icar\Rice_and_Maize_Dataset")

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

CLASS_MAPPING = {
    ("Rice", "05_Leaf_folder"): "Rice - Leaf Folder",
    ("Rice", "06_Rice_skipper"): "Rice - Rice Skipper",
    ("Rice", "07_White_stem_borer"): "Rice - White Stem Borer",
    ("Rice", "08_Yellow_stem_borer"): "Rice - Yellow Stem Borer",
    ("Maize", "01_aphid"): "Maize - Aphid",
    ("Maize", "02_fall_armyworm"): "Maize - Fall Armyworm",
    ("Maize", "03_FAW_symptoms"): "Maize - Fall Armyworm",
}

records = []
failed = []
exact_groups = defaultdict(list)

print("\n========== CHECKING PEST DATASET ==========\n")

for (crop, folder), label in CLASS_MAPPING.items():

    directory = ROOT / crop / "Insect-pests" / folder

    if not directory.is_dir():
        raise SystemExit(f"Missing directory: {directory}")

    for path in sorted(directory.rglob("*")):

        if not path.is_file():
            continue

        if path.suffix.lower() not in EXTENSIONS:
            continue

        try:
            with Image.open(path) as source:

                image = ImageOps.exif_transpose(source)
                image = image.convert("RGB")

                width, height = image.size

                if min(width, height) < 32:
                    raise ValueError("Image dimensions too small")

                visual_hash = imagehash.phash(image)

            file_hash = hashlib.sha256(path.read_bytes()).hexdigest()

            record = {
                "path": path,
                "label": label,
                "file_hash": file_hash,
                "visual_hash": visual_hash,
            }

            records.append(record)
            exact_groups[file_hash].append(record)

        except Exception as error:

            failed.append((path, str(error)))


# Identify exact duplicates and conflicting labels

unique_records = []
exact_duplicates = 0
conflicting_groups = 0
conflicting_records = 0

for group in exact_groups.values():

    labels = {record["label"] for record in group}

    if len(labels) > 1:

        conflicting_groups += 1
        conflicting_records += len(group)

        print("\nConflicting exact duplicate:")

        for record in group:
            print(record["label"], record["path"])

        continue

    unique_records.append(group[0])

    exact_duplicates += len(group) - 1


# Identify visually similar images

similar_pairs = 0
cross_label_pairs = 0

for i in range(len(unique_records)):

    first = unique_records[i]

    for j in range(i + 1, len(unique_records)):

        second = unique_records[j]

        distance = first["visual_hash"] - second["visual_hash"]

        if distance <= 4:

            similar_pairs += 1

            if first["label"] != second["label"]:
                cross_label_pairs += 1


# Print final summary

counts = Counter(record["label"] for record in unique_records)

print("\n========== CLASS COUNTS ==========\n")

for label, count in sorted(counts.items()):
    print(f"{label}: {count}")

print("\n========== SUMMARY ==========\n")

print(f"Total images checked: {len(records) + len(failed)}")
print(f"Invalid images: {len(failed)}")
print(f"Exact duplicate copies: {exact_duplicates}")
print(f"Conflicting exact duplicate groups: {conflicting_groups}")
print(f"Conflicting records: {conflicting_records}")
print(f"Remaining exact-unique images: {len(unique_records)}")
print(f"Potential visual duplicate pairs: {similar_pairs}")
print(f"Cross-label visual pairs: {cross_label_pairs}")

if failed:

    print("\n========== INVALID IMAGES ==========\n")

    for path, error in failed:
        print(f"{path}: {error}")

print("\nCheck complete.")
print("No original images were modified or deleted.")
