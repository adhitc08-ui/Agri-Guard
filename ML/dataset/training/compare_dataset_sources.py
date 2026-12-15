import os
import random
import pandas as pd

from PIL import Image, ImageDraw, ImageFont

MANIFEST = "ML/dataset/processed/clean_manifest.csv"

OUTPUT_DIR = "ML/dataset/processed/source_comparison"

SAMPLES_PER_SOURCE = 8
IMAGE_SIZE = (220, 180)
RANDOM_SEED = 42

random.seed(RANDOM_SEED)

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(MANIFEST)

comparison_classes = [
    "Maize - Healthy",
    "Rice - Brown Spot",
    "Rice - Healthy",
]

sources = [
    "15_Crop_Dataset",
    "ICAR",
]


def create_contact_sheet(label):

    class_df = df[df["label"] == label]

    selected = {}

    for source in sources:

        source_df = class_df[class_df["source"] == source]

        available = source_df.to_dict("records")

        sample_count = min(SAMPLES_PER_SOURCE, len(available))

        selected[source] = random.sample(available, sample_count)

    rows = max(len(selected[source]) for source in sources)

    cell_width = IMAGE_SIZE[0]
    cell_height = IMAGE_SIZE[1] + 45

    sheet = Image.new("RGB", (cell_width * 2, 80 + rows * cell_height), "white")

    draw = ImageDraw.Draw(sheet)

    draw.text((10, 10), label, fill="black")

    draw.text((10, 45), "15_Crop_Dataset", fill="black")

    draw.text((cell_width + 10, 45), "ICAR", fill="black")

    for column, source in enumerate(sources):

        for row, record in enumerate(selected[source]):

            path = record["image_path"]

            x = column * cell_width
            y = 80 + row * cell_height

            try:

                with Image.open(path) as original:

                    image = original.convert("RGB")
                    image.thumbnail(IMAGE_SIZE)

                image_x = x + (cell_width - image.width) // 2

                image_y = y + (IMAGE_SIZE[1] - image.height) // 2

                sheet.paste(image, (image_x, image_y))

                filename = os.path.basename(path)

                draw.text((x + 5, y + IMAGE_SIZE[1] + 5), filename[:30], fill="black")

            except Exception as error:

                draw.text((x + 5, y + 10), f"Could not open: {error}", fill="red")

    safe_name = label.replace(" ", "_").replace("-", "")

    output_path = os.path.join(OUTPUT_DIR, f"{safe_name}_comparison.jpg")

    sheet.save(output_path, quality=90)

    print(f"Saved: {output_path}")


for label in comparison_classes:

    print(f"\nComparing: {label}")

    create_contact_sheet(label)


print("\nSource comparison completed.")
