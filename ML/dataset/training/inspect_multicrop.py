from pathlib import Path
from collections import Counter

# Location of the 15-crop dataset
DATASET_PATH = Path(
    r"datasets\15 Crops\15 Crop 45 Disease and Healthy Leaf dataset\15 Crop 45 Disease and Healthy Leaf dataset"
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

TARGET_CROPS = ["tomato", "potato", "rice", "wheat", "maize", "cotton"]


def count_images(folder):
    images = [
        file
        for file in folder.rglob("*")
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    formats = Counter(image.suffix.lower() for image in images)

    return len(images), formats


def main():

    print("\nAGRIGUARD - MULTICROP DATASET INSPECTOR")
    print("=" * 65)

    if not DATASET_PATH.exists():
        print("ERROR: Dataset folder not found!")
        print(DATASET_PATH)
        return

    categories = sorted(folder for folder in DATASET_PATH.iterdir() if folder.is_dir())

    print(f"\nTotal categories found: {len(categories)}")

    total_images = 0
    crop_counts = {crop: 0 for crop in TARGET_CROPS}

    print("\nCATEGORY-WISE IMAGE COUNTS")
    print("-" * 65)

    for category in categories:

        count, formats = count_images(category)
        total_images += count

        name = category.name.lower()

        matched_crops = [crop for crop in TARGET_CROPS if crop in name]

        for crop in matched_crops:
            crop_counts[crop] += count

        crop_label = ", ".join(matched_crops) if matched_crops else "Other"

        print(f"\nCategory: {category.name}")
        print(f"Images: {count}")
        print(f"Crop match: {crop_label}")
        print(f"Formats: {dict(formats)}")

    print("\n" + "=" * 65)
    print("SUMMARY")
    print("=" * 65)

    print(f"\nTotal categories: {len(categories)}")
    print(f"Total images: {total_images}")

    print("\nOUR SIX TARGET CROPS")
    print("-" * 65)

    for crop, count in crop_counts.items():
        print(f"{crop.title()}: {count} images in matching categories")

    print("\nINSPECTION COMPLETE!")


if __name__ == "__main__":
    main()
