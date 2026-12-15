import csv
import imagehash

from PIL import Image
from pathlib import Path
from collections import defaultdict
from itertools import combinations

# --------------------------------------------------
# FILE LOCATIONS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_DIR = PROJECT_ROOT / "ML" / "dataset" / "processed"

MANIFEST_FILE = DATASET_DIR / "clean_manifest.csv"

REPORT_FILE = DATASET_DIR / "visual_duplicate_report.csv"

# Maximum pHash distance to flag as a candidate.
# Lower = stricter comparison.
# Higher = more potential matches, but more false positives.
HASH_THRESHOLD = 6


# --------------------------------------------------
# CALCULATE PERCEPTUAL HASH
# --------------------------------------------------


def calculate_phash(image_path):

    try:
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            return int(str(imagehash.phash(img)), 16)

    except Exception:
        return None


# --------------------------------------------------
# HAMMING DISTANCE
# --------------------------------------------------


def hamming_distance(hash1, hash2):
    return (hash1 ^ hash2).bit_count()


# --------------------------------------------------
# CHECK VISUAL DUPLICATES
# --------------------------------------------------


def check_visual_duplicates():

    if not MANIFEST_FILE.is_file():
        print("ERROR: Clean manifest not found!")
        print(MANIFEST_FILE)
        return

    print("Loading clean manifest...")

    with open(MANIFEST_FILE, "r", newline="", encoding="utf-8") as file:

        reader = csv.DictReader(file)
        records = list(reader)

    print(f"Images to inspect: {len(records)}")

    # --------------------------------------------------
    # GENERATE HASHES
    # --------------------------------------------------

    hashes = []
    failed_images = []

    print("\nCalculating perceptual hashes...")

    for index, row in enumerate(records, start=1):

        image_hash = calculate_phash(row["image_path"])

        if image_hash is None:
            failed_images.append(row)
            continue

        hashes.append({"index": index - 1, "hash": image_hash, "record": row})

        if index % 1000 == 0:
            print(f"Processed {index}/{len(records)} images")

    # --------------------------------------------------
    # GENERATE CANDIDATE PAIRS
    # --------------------------------------------------

    # Divide each 64-bit hash into eight 8-bit sections.
    # Images with Hamming distance <= 6 must share
    # at least one identical section.

    buckets = defaultdict(list)

    for item in hashes:

        value = item["hash"]

        for band in range(8):

            section = (value >> (band * 8)) & 0xFF

            buckets[(band, section)].append(item)

    print("\nSearching for visually similar candidates...")

    matches = {}

    for bucket_items in buckets.values():

        if len(bucket_items) < 2:
            continue

        for first, second in combinations(bucket_items, 2):

            first_id = first["index"]
            second_id = second["index"]

            pair = (min(first_id, second_id), max(first_id, second_id))

            if pair in matches:
                continue

            distance = hamming_distance(first["hash"], second["hash"])

            if distance <= HASH_THRESHOLD:

                matches[pair] = {"first": first, "second": second, "distance": distance}

    # --------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------

    with open(REPORT_FILE, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                "image_1",
                "image_2",
                "crop_1",
                "crop_2",
                "label_1",
                "label_2",
                "hash_distance",
                "same_label",
            ]
        )

        for match in matches.values():

            first = match["first"]["record"]
            second = match["second"]["record"]

            writer.writerow(
                [
                    first["image_path"],
                    second["image_path"],
                    first["crop"],
                    second["crop"],
                    first["label"],
                    second["label"],
                    match["distance"],
                    first["label"] == second["label"],
                ]
            )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    same_label = 0
    different_label = 0

    for match in matches.values():

        first = match["first"]["record"]
        second = match["second"]["record"]

        if first["label"] == second["label"]:
            same_label += 1
        else:
            different_label += 1

    print("\n========== VISUAL DUPLICATE ANALYSIS ==========")

    print(f"Images processed: {len(hashes)}")
    print(f"Failed images: {len(failed_images)}")

    print(f"\nPotentially similar image pairs: {len(matches)}")
    print(f"Same-label pairs: {same_label}")
    print(f"Different-label pairs: {different_label}")

    print(f"\nHash threshold: {HASH_THRESHOLD}")

    if failed_images:
        print("\nFirst 10 failed images:")

        for row in failed_images[:10]:
            print(row["image_path"])

    print("\nReport saved to:")
    print(REPORT_FILE)

    print("\nVisual duplicate analysis completed.")
    print("Remember: flagged pairs require manual review.")


if __name__ == "__main__":
    check_visual_duplicates()
