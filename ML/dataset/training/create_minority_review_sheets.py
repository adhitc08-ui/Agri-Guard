import os
import re
import pandas as pd

from PIL import Image, ImageDraw, ImageOps

MANIFEST = "ML/dataset/processed/clean_manifest.csv"

OUTPUT_DIR = "ML/dataset/processed/minority_review"

THUMBNAIL_SIZE = (180, 155)

COLUMNS = 5

CELL_WIDTH = 210
CELL_HEIGHT = 210

BACKGROUND = "white"
TEXT_COLOR = "black"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(MANIFEST)

# Select classes containing 100 or fewer images.
counts = df["label"].value_counts()

minority_labels = sorted(counts[counts <= 100].index.tolist())

review_records = []

print("Creating minority-class review sheets...")
print("Minority classes:", len(minority_labels))


def safe_filename(text):
    return re.sub(r"[^A-Za-z0-9_-]", "_", text)


def create_contact_sheet(label):

    class_df = df[df["label"] == label].sort_values("image_path")

    records = class_df.to_dict("records")

    total = len(records)

    rows = (total + COLUMNS - 1) // COLUMNS

    header_height = 85

    sheet = Image.new(
        "RGB", (COLUMNS * CELL_WIDTH, header_height + rows * CELL_HEIGHT), BACKGROUND
    )

    draw = ImageDraw.Draw(sheet)

    draw.text((15, 12), label, fill=TEXT_COLOR)

    draw.text((15, 42), f"Total images: {total}", fill=TEXT_COLOR)

    for index, record in enumerate(records):

        path = record["image_path"]
        source = record["source"]

        column = index % COLUMNS
        row = index // COLUMNS

        x = column * CELL_WIDTH
        y = header_height + row * CELL_HEIGHT

        review_id = index + 1

        try:

            with Image.open(path) as original:

                image = ImageOps.exif_transpose(original).convert("RGB")

                image.thumbnail(THUMBNAIL_SIZE)

            image_x = x + (CELL_WIDTH - image.width) // 2

            image_y = y + 5

            sheet.paste(image, (image_x, image_y))

            filename = os.path.basename(path)

            draw.text((x + 5, y + 165), f"ID: {review_id}", fill=TEXT_COLOR)

            draw.text((x + 5, y + 181), f"Source: {source}", fill=TEXT_COLOR)

            draw.text((x + 5, y + 197), filename[:27], fill=TEXT_COLOR)

            review_records.append(
                {
                    "review_id": review_id,
                    "label": label,
                    "crop": record["crop"],
                    "disease": record["disease"],
                    "source": source,
                    "image_path": path,
                    "review_status": "NOT_REVIEWED",
                    "notes": "",
                }
            )

        except Exception as error:

            draw.text((x + 5, y + 20), f"FAILED: {str(error)[:30]}", fill="red")

            print("Could not process:", path, error)

    output_path = os.path.join(OUTPUT_DIR, safe_filename(label) + ".jpg")

    sheet.save(output_path, quality=92)

    print(f"Created: {output_path} ({total} images)")


for label in minority_labels:

    print(f"\nProcessing: {label}")

    create_contact_sheet(label)


# Save an index to make it easier to identify images
# that need correction or removal later.

review_df = pd.DataFrame(review_records)

review_csv = os.path.join(OUTPUT_DIR, "minority_review_index.csv")

review_df.to_csv(review_csv, index=False)

print("\n================================")
print("MINORITY REVIEW SHEETS COMPLETE")
print("================================")

print("Classes:", len(minority_labels))
print("Images indexed:", len(review_records))

print("Output directory:", OUTPUT_DIR)
print("Review index:", review_csv)
