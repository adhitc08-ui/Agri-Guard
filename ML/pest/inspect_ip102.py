from pathlib import Path
from collections import Counter

ROOT = Path(r"datasets\IPest")
IMAGE_DIR = ROOT / "ip102_v1.1" / "images"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

print("\n========== IP102 DATASET INSPECTION ==========\n")

if not IMAGE_DIR.is_dir():
    raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")

images = [
    path
    for path in IMAGE_DIR.rglob("*")
    if path.is_file() and path.suffix.lower() in EXTENSIONS
]

print(f"Total images found: {len(images)}")

image_names = {path.name for path in images}

print("\n========== ANNOTATION FILES ==========\n")

for filename in ["classes.txt", "train.txt", "val.txt", "test.txt"]:

    matches = list(ROOT.rglob(filename))

    if not matches:
        print(f"{filename}: NOT FOUND")
        continue

    if len(matches) > 1:
        print(f"{filename}: MULTIPLE FILES FOUND")
        for match in matches:
            print(match)
        continue

    path = matches[0]

    print(f"\nFile: {filename}")
    print(f"Location: {path}")

    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]

    if filename == "classes.txt":
        print(f"Total classes: {len(lines)}")

        print("\n========== CLASS MAPPING ==========")

        for line in lines:
            print(line)

        continue

    counts = Counter()
    missing = 0
    invalid = 0

    for line in lines:
        parts = line.split()

        if len(parts) != 2:
            invalid += 1
            continue

        image_name, class_id = parts

        try:
            class_id = int(class_id)
        except ValueError:
            invalid += 1
            continue

        counts[class_id] += 1

        if image_name not in image_names:
            missing += 1

    print(f"Total annotation records: {len(lines)}")
    print(f"Missing images: {missing}")
    print(f"Invalid annotations: {invalid}")

    print("\nCandidate pest class counts:")

    for class_id in [1, 2, 5, 24, 25]:
        print(f"Class {class_id}: {counts[class_id]} images")

print("\n========== INSPECTION COMPLETE ==========")
print("No original files were modified or deleted.")
