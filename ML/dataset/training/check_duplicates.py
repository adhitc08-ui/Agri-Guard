import csv
import hashlib
from pathlib import Path
from collections import defaultdict

# --------------------------------------------------
# FILE LOCATIONS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MANIFEST_FILE = PROJECT_ROOT / "ML" / "dataset" / "processed" / "disease_manifest.csv"

REPORT_FILE = PROJECT_ROOT / "ML" / "dataset" / "processed" / "duplicate_report.csv"


# --------------------------------------------------
# GENERATE IMAGE HASH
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
# CHECK DUPLICATES
# --------------------------------------------------


def check_duplicates():

    if not MANIFEST_FILE.exists():
        print("ERROR: Manifest file not found!")
        return

    hash_groups = defaultdict(list)

    print("Reading manifest...")

    with open(MANIFEST_FILE, "r", newline="", encoding="utf-8") as file:

        reader = csv.DictReader(file)
        records = list(reader)

    total = len(records)

    print(f"Total images: {total}")
    print("\nCalculating image hashes...")
    print("This may take a little while.\n")

    failed = []

    for index, row in enumerate(records, start=1):

        image_path = Path(row["image_path"])

        image_hash = calculate_hash(image_path)

        if image_hash is None:
            failed.append(str(image_path))
            continue

        hash_groups[image_hash].append(row)

        if index % 1000 == 0:
            print(f"Processed {index}/{total} images")

    # --------------------------------------------------
    # FIND DUPLICATE GROUPS
    # --------------------------------------------------

    duplicate_groups = []

    for image_hash, group in hash_groups.items():

        if len(group) > 1:

            duplicate_groups.append({"hash": image_hash, "records": group})

    # --------------------------------------------------
    # CLASSIFY DUPLICATES
    # --------------------------------------------------

    conflicting_groups = []
    same_label_groups = []

    for group in duplicate_groups:

        labels = {record["label"] for record in group["records"]}

        if len(labels) > 1:
            conflicting_groups.append(group)
        else:
            same_label_groups.append(group)

    duplicate_records = sum(len(group["records"]) for group in duplicate_groups)

    extra_copies = sum(len(group["records"]) - 1 for group in duplicate_groups)

    # --------------------------------------------------
    # SAVE DUPLICATE REPORT
    # --------------------------------------------------

    with open(REPORT_FILE, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                "image_hash",
                "image_path",
                "crop",
                "disease",
                "label",
                "source",
                "conflicting_labels",
            ]
        )

        for group in duplicate_groups:

            labels = {record["label"] for record in group["records"]}

            conflicting = len(labels) > 1

            for record in group["records"]:

                writer.writerow(
                    [
                        group["hash"],
                        record["image_path"],
                        record["crop"],
                        record["disease"],
                        record["label"],
                        record["source"],
                        conflicting,
                    ]
                )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n========== DUPLICATE ANALYSIS ==========")

    print(f"Total images: {total}")
    print(f"Successfully hashed: {total - len(failed)}")
    print(f"Failed images: {len(failed)}")

    print(f"\nDuplicate groups: {len(duplicate_groups)}")
    print(f"Records in duplicate groups: {duplicate_records}")
    print(f"Extra duplicate copies: {extra_copies}")

    print(f"\nSame-label duplicate groups: " f"{len(same_label_groups)}")

    print(f"Conflicting-label duplicate groups: " f"{len(conflicting_groups)}")

    if failed:
        print("\nFirst 10 failed image paths:")

        for path in failed[:10]:
            print(path)

    if conflicting_groups:

        print("\nWARNING: Identical images have different labels!")

        for group in conflicting_groups[:10]:

            print("\nDuplicate group:")

            for record in group["records"]:
                print(
                    f'{record["crop"]} - '
                    f'{record["disease"]}: '
                    f'{record["image_path"]}'
                )

    print("\nReport saved to:")
    print(REPORT_FILE)

    print("\nDuplicate analysis completed.")


if __name__ == "__main__":
    check_duplicates()
