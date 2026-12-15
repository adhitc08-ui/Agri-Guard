from pathlib import Path
import random

from PIL import Image, ImageOps, ImageDraw


# Dataset location
DATASET_ROOT = Path(
    r"datasets\Icar\Rice_and_Maize_Dataset"
)

OUTPUT_DIR = Path(__file__).resolve().parent

CROPS = ["Rice", "Maize"]

VALID_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".webp", ".bmp", ".tif", ".tiff"
}

SAMPLES_PER_CLASS = 5
IMAGE_WIDTH = 220
IMAGE_HEIGHT = 200
HEADER_HEIGHT = 40
PADDING = 10

random.seed(42)

categories = []

print("\n========== PEST DATASET INSPECTION ==========\n")

for crop in CROPS:

    pest_folder = DATASET_ROOT / crop / "Insect-pests"

    if not pest_folder.exists():
        print(f"Missing folder: {pest_folder}")
        continue

    for category in sorted(pest_folder.iterdir()):

        if not category.is_dir():
            continue

        images = sorted(
            path for path in category.rglob("*")
            if path.is_file()
            and path.suffix.lower() in VALID_EXTENSIONS
        )

        if not images:
            continue

        category_name = category.name.split("_", 1)[-1]
        category_name = category_name.replace("_", " ").title()

        label = f"{crop} - {category_name}"

        categories.append((label, images))

        print(f"{label}: {len(images)} images")


if not categories:
    raise SystemExit("No pest categories found.")


# Create the contact sheet
sheet_width = (
    SAMPLES_PER_CLASS * (IMAGE_WIDTH + PADDING)
    + PADDING
)

row_height = IMAGE_HEIGHT + HEADER_HEIGHT + PADDING

sheet_height = len(categories) * row_height + PADDING

sheet = Image.new(
    "RGB",
    (sheet_width, sheet_height),
    "white"
)

draw = ImageDraw.Draw(sheet)


for row, (label, images) in enumerate(categories):

    selected = random.sample(
        images,
        min(SAMPLES_PER_CLASS, len(images))
    )

    row_y = row * row_height + PADDING

    draw.text(
        (PADDING, row_y),
        f"{label} | Total: {len(images)}",
        fill="black"
    )

    for column, image_path in enumerate(selected):

        x = PADDING + column * (IMAGE_WIDTH + PADDING)
        y = row_y + HEADER_HEIGHT

        try:

            with Image.open(image_path) as source:

                image = ImageOps.exif_transpose(source)
                image = image.convert("RGB")

                image = ImageOps.contain(
                    image,
                    (IMAGE_WIDTH, IMAGE_HEIGHT)
                )

                canvas = Image.new(
                    "RGB",
                    (IMAGE_WIDTH, IMAGE_HEIGHT),
                    "#eeeeee"
                )

                canvas.paste(
                    image,
                    (
                        (IMAGE_WIDTH - image.width) // 2,
                        (IMAGE_HEIGHT - image.height) // 2
                    )
                )

                sheet.paste(canvas, (x, y))

        except Exception as error:

            print(f"Failed: {image_path.name}: {error}")

            draw.text(
                (x + 10, y + 20),
                "Image failed to load",
                fill="red"
            )


output_path = OUTPUT_DIR / "pest_contact_sheet.jpg"

sheet.save(output_path, quality=95)

total_images = sum(
    len(images) for _, images in categories
)

print("\n========== SUMMARY ==========")
print(f"Categories: {len(categories)}")
print(f"Total images: {total_images}")
print(f"Contact sheet saved: {output_path}")
print("\nInspection complete.")
