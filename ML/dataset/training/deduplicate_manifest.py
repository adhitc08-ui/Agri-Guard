import csv
import hashlib
from pathlib import Path
from collections import defaultdict

# --------------------------------------------------
# FILE LOCATIONS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_DIR = PROJECT_ROOT / "ML" / "dataset" / "processed"

MANIFEST_FILE = DATASET_DIR / "disease_manifest.csv"

CLEAN_MANIFEST = DATASET_DIR / "clean_manifest.csv"

CONFLICT_REPORT = DATASET_DIR / "excluded_conflicts.csv"


# --------------------------------------------------
# HASH FUNCTION
# --------------------------------------------------


def calculate_hash(image_path):

    sha256 = hashlib.sha256()

    try:
        with open(image_path, "rb") as image:
            for chunk in iter(lambda: image.read(1024 * 1024), b""):
                sha256.update(chunk)

        return sha256.hexdigest()

    except OSError:
        return None


# --------------------------------------------------
# LOAD MANIFEST
# --------------------------------------------------


def deduplicate_manifest():

    if not MANIFEST_FILE.is_file():
        print("ERROR: Original manifest not found!")
        return

    print("Loading original manifest...")

    with open(MANIFEST_FILE, "r", newline="", encoding="utf-8") as file:

        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames
        records = list(reader)

    if not fieldnames:
        print("ERROR: Manifest has no columns!")
        return

    print(f"Original records: {len(records)}")

    # --------------------------------------------------
    # GROUP IMAGES BY HASH
    # --------------------------------------------------

    hash_groups = defaultdict(list)
    failed_images = []

    print("\nCalculating image hashes...")

    for index, row in enumerate(records, start=1):

        image_path = Path(row["image_path"])
        image_hash = calculate_hash(image_path)

        if image_hash is None:
            failed_images.append(row)
            continue

        hash_groups[image_hash].append(row)

        if index % 1000 == 0:
            print(f"Processed {index}/{len(records)} images")

    # --------------------------------------------------
    # CREATE CLEAN MANIFEST
    # --------------------------------------------------

    clean_records = []
    excluded_records = []

    same_label_groups = 0
    conflicting_groups = 0
    removed_duplicates = 0

    for image_hash, group in hash_groups.items():

        labels = {row["label"] for row in group}

        # Conflicting labels: exclude the entire group
        if len(labels) > 1:

            conflicting_groups += 1

            for row in group:
                excluded = row.copy()
                excluded["image_hash"] = image_hash
                excluded["exclusion_reason"] = "Identical image has conflicting labels"

                excluded_records.append(excluded)

        # Same label: retain one copy
        elif len(group) > 1:

            same_label_groups += 1

            clean_records.append(group[0])

            removed_duplicates += len(group) - 1

        # Unique image
        else:
            clean_records.append(group[0])

    # --------------------------------------------------
    # SAVE CLEAN MANIFEST
    # --------------------------------------------------

    with open(CLEAN_MANIFEST, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerows(clean_records)

    # --------------------------------------------------
    # SAVE CONFLICT REPORT
    # --------------------------------------------------

    conflict_fields = fieldnames + ["image_hash", "exclusion_reason"]

    with open(CONFLICT_REPORT, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=conflict_fields)

        writer.writeheader()
        writer.writerows(excluded_records)

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n========== DEDUPLICATION SUMMARY ==========")

    print(f"Original records: {len(records)}")
    print(f"Unique hash groups: {len(hash_groups)}")

    print(f"Same-label duplicate groups: {same_label_groups}")
    print(f"Removed duplicate copies: {removed_duplicates}")

    print(f"Conflicting-label groups: {conflicting_groups}")
    print(f"Excluded conflicting records: {len(excluded_records)}")

    print(f"Failed images: {len(failed_images)}")

    print(f"\nClean manifest records: {len(clean_records)}")

    print("\nClean manifest saved to:")
    print(CLEAN_MANIFEST)

    print("\nConflict report saved to:")
    print(CONFLICT_REPORT)

    if failed_images:
        print("\nWARNING: Some images could not be read.")

    if not failed_images and len(clean_records) + len(
        excluded_records
    ) + removed_duplicates == len(records):
        print("\nSUCCESS: Deduplication accounting checks out!")
    else:
        print("\nWARNING: Please investigate the record counts.")


if __name__ == "__main__":
    deduplicate_manifest()
