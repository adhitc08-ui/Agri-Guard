from pathlib import Path
from collections import Counter

# ICAR dataset location
DATASET_PATH = Path(r"datasets\Icar\Rice_and_Maize_Dataset")

# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def inspect_folder(folder):
    """Count images and formats inside a folder."""

    images = [
        file
        for file in folder.rglob("*")
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    formats = Counter(image.suffix.lower() for image in images)

    return len(images), formats


def inspect_crop(crop_name):

    crop_path = DATASET_PATH / crop_name

    if not crop_path.exists():
        print(f"\n{crop_name}: Folder not found!")
        return

    print("\n" + "=" * 55)
    print(f"             {crop_name.upper()} DATASET")
    print("=" * 55)

    total_images = 0

    for category in sorted(crop_path.iterdir()):

        if not category.is_dir():
            continue

        count, formats = inspect_folder(category)

        total_images += count

        print(f"\nCategory: {category.name}")
        print(f"Total images: {count}")

        if category.name.lower() == "disease":

            for disease in sorted(category.iterdir()):

                if disease.is_dir():
                    disease_count, _ = inspect_folder(disease)

                    print(f"   - {disease.name}: " f"{disease_count} images")

        print(f"Formats: {dict(formats)}")

    print("\nTotal images in", crop_name, ":", total_images)


def main():

    print("\nAGRI GUARD - DATASET INSPECTOR")

    if not DATASET_PATH.exists():
        print("\nERROR: Dataset path not found!")
        print(DATASET_PATH)
        return

    inspect_crop("Rice")
    inspect_crop("Maize")

    print("\n" + "=" * 55)
    print("          DATASET INSPECTION COMPLETE")
    print("=" * 55)


if __name__ == "__main__":
    main()
