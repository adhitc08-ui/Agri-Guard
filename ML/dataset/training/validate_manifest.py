import csv
from pathlib import Path
from collections import Counter

# --------------------------------------------------
# FILE LOCATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MANIFEST_FILE = PROJECT_ROOT / "ML" / "dataset" / "processed" / "disease_manifest.csv"

EXPECTED_TOTAL = 19833

# Expected crop-disease combinations
EXPECTED_CLASSES = {
    "Tomato": [
        "Healthy",
        "Leaf Blight",
        "Septoria Leaf Spot",
    ],
    "Potato": [
        "Healthy",
        "Early Blight",
        "Late Blight",
    ],
    "Rice": [
        "Healthy",
        "Brown Spot",
        "Leaf Blast",
        "Bacterial Leaf Blight",
        "False Smut",
        "Leaf Sheath Blight",
    ],
    "Wheat": [
        "Healthy",
        "Brown Rust",
        "Yellow Rust",
    ],
    "Maize": [
        "Healthy",
        "Leaf Spot",
        "Streak Virus",
        "Maydis Leaf Blight",
        "Turcicum Leaf Blight",
        "Curvularia Leaf Spot",
        "Sorghum Downy Mildew",
    ],
    "Cotton": [
        "Healthy",
        "Bacterial Blight",
        "Curl Virus",
    ],
}


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------


def validate_manifest():

    if not MANIFEST_FILE.exists():
        print("ERROR: Manifest file not found!")
        print(MANIFEST_FILE)
        return

    records = []

    missing_files = []
    duplicate_paths = []
    incorrect_labels = []
    unknown_classes = []

    seen_paths = set()

    print("Reading manifest...")

    with open(MANIFEST_FILE, "r", newline="", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        required_columns = {
            "image_path",
            "crop",
            "disease",
            "label",
            "source",
        }

        if not required_columns.issubset(reader.fieldnames or []):
            print("ERROR: Required CSV columns are missing!")
            return

        for row in reader:
            records.append(row)

            image_path = Path(row["image_path"])

            # Check whether image exists
            if not image_path.is_file():
                missing_files.append(row["image_path"])

            # Check duplicate paths
            normalized_path = str(image_path.resolve()).lower()

            if normalized_path in seen_paths:
                duplicate_paths.append(row["image_path"])
            else:
                seen_paths.add(normalized_path)

            # Check label consistency
            expected_label = f'{row["crop"]} - {row["disease"]}'

            if row["label"] != expected_label:
                incorrect_labels.append(row)

            # Check whether class is expected
            crop = row["crop"]
            disease = row["disease"]

            if crop not in EXPECTED_CLASSES or disease not in EXPECTED_CLASSES[crop]:
                unknown_classes.append(row)

    # --------------------------------------------------
    # COUNT RECORDS
    # --------------------------------------------------

    crop_counts = Counter()
    class_counts = Counter()
    source_counts = Counter()

    for row in records:
        crop_counts[row["crop"]] += 1

        class_name = f'{row["crop"]} - {row["disease"]}'

        class_counts[class_name] += 1

        source_counts[row["source"]] += 1

    # --------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------

    print("\n========== MANIFEST VALIDATION ==========")

    print(f"\nTotal records: {len(records)}")
    print(f"Expected records: {EXPECTED_TOTAL}")

    print("\n--- Images per crop ---")

    for crop in sorted(EXPECTED_CLASSES):
        print(f"{crop}: {crop_counts[crop]}")

    print("\n--- Images per disease class ---")

    for crop, diseases in EXPECTED_CLASSES.items():
        for disease in diseases:
            label = f"{crop} - {disease}"
            count = class_counts[label]

            print(f"{label}: {count}")

            if count == 0:
                print("  WARNING: Missing class!")

    print("\n--- Dataset sources ---")

    for source, count in source_counts.items():
        print(f"{source}: {count}")

    # --------------------------------------------------
    # ERRORS
    # --------------------------------------------------

    print("\n========== ERROR CHECKS ==========")

    print(f"Missing image files: {len(missing_files)}")
    print(f"Duplicate image paths: {len(duplicate_paths)}")
    print(f"Incorrect labels: {len(incorrect_labels)}")
    print(f"Unexpected classes: {len(unknown_classes)}")

    if missing_files:
        print("\nFirst 10 missing files:")
        for path in missing_files[:10]:
            print(path)

    if duplicate_paths:
        print("\nFirst 10 duplicate paths:")
        for path in duplicate_paths[:10]:
            print(path)

    if incorrect_labels:
        print("\nIncorrect label examples:")
        for row in incorrect_labels[:10]:
            print(row)

    if unknown_classes:
        print("\nUnexpected class examples:")
        for row in unknown_classes[:10]:
            print(row)

    # --------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------

    print("\n========== FINAL RESULT ==========")

    problems = (
        len(missing_files)
        + len(duplicate_paths)
        + len(incorrect_labels)
        + len(unknown_classes)
    )

    missing_classes = [
        f"{crop} - {disease}"
        for crop, diseases in EXPECTED_CLASSES.items()
        for disease in diseases
        if class_counts[f"{crop} - {disease}"] == 0
    ]

    if len(records) == EXPECTED_TOTAL and problems == 0 and not missing_classes:
        print("SUCCESS: Basic manifest validation passed!")
    else:
        print("WARNING: Manifest needs further inspection.")

    print("\nValidation completed.")


if __name__ == "__main__":
    validate_manifest()
