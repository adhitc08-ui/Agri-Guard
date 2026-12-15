from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageOps, ImageDraw
import random

ROOT = Path(r"datasets\IPest\ip102_v1.1")

IMAGE_DIR = ROOT / "images"
OUTPUT_DIR = Path(__file__).resolve().parent

random.seed(42)

CANDIDATES = {
    0: "Rice Leaf Roller",
    1: "Rice Leaf Caterpillar",
    3: "Asiatic Rice Borer",
    4: "Yellow Rice Borer",
    23: "Army Worm",
    24: "Aphids",
}

SPLITS = ["train", "val", "test"]
SAMPLES_PER_CLASS = 6

records = defaultdict(lambda: defaultdict(list))

# Locate images
image_lookup = {
    path.name: path
    for path in IMAGE_DIR.rglob("*")
    if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
}

# Read annotations
for split in SPLITS:
    annotation_file = ROOT / f"{split}.txt"

    if not annotation_file.is_file():
        raise FileNotFoundError(annotation_file)

    for line in annotation_file.read_text(encoding="utf-8-sig").splitlines():

        if not line.strip():
            continue

        filename, class_id = line.split()
        class_id = int(class_id)

        if class_id not in CANDIDATES:
            continue

        image_path = image_lookup.get(filename)

        if image_path is not None:
            records[class_id][split].append(image_path)

# Print corrected counts
print("\n========== IP102 CANDIDATE CLASSES ==========\n")

grand_total = 0

for class_id, name in CANDIDATES.items():

    train = len(records[class_id]["train"])
    val = len(records[class_id]["val"])
    test = len(records[class_id]["test"])

    total = train + val + test
    grand_total += total

    print(f"Class {class_id}: {name}")
    print(f"  Train: {train}")
    print(f"  Validation: {val}")
    print(f"  Test: {test}")
    print(f"  Total: {total}\n")

print(f"Total candidate images: {grand_total}")

# Contact sheet settings
TILE_WIDTH = 220
TILE_HEIGHT = 220
HEADER_HEIGHT = 35
PADDING = 10

sheet_width = SAMPLES_PER_CLASS * TILE_WIDTH + PADDING * 2

sheet_height = len(CANDIDATES) * (TILE_HEIGHT + HEADER_HEIGHT) + PADDING * 2

sheet = Image.new("RGB", (sheet_width, sheet_height), "white")

draw = ImageDraw.Draw(sheet)

# Generate contact sheet
for row, (class_id, name) in enumerate(CANDIDATES.items()):

    # Use training images only
    # Keep validation and test images unseen
    available = records[class_id]["train"]

    samples = random.sample(available, min(SAMPLES_PER_CLASS, len(available)))

    y = PADDING + row * (TILE_HEIGHT + HEADER_HEIGHT)

    draw.text((PADDING, y + 8), f"Class {class_id}: {name}", fill="black")

    for col, image_path in enumerate(samples):

        x = PADDING + col * TILE_WIDTH

        try:
            with Image.open(image_path) as img:

                img = ImageOps.exif_transpose(img)
                img = img.convert("RGB")

                img = ImageOps.contain(img, (TILE_WIDTH - 10, TILE_HEIGHT - 25))

                paste_x = x + (TILE_WIDTH - img.width) // 2

                paste_y = y + HEADER_HEIGHT

                sheet.paste(img, (paste_x, paste_y))

                draw.text(
                    (x + 5, y + HEADER_HEIGHT + TILE_HEIGHT - 20),
                    image_path.name,
                    fill="black",
                )

        except Exception as error:
            print(f"Failed: {image_path.name}: {error}")

output_path = OUTPUT_DIR / "ip102_contact_sheet.jpg"

sheet.save(output_path, quality=95)

print("\n========== INSPECTION COMPLETE ==========")
print(f"Contact sheet saved: {output_path}")
print("No original images were modified or deleted.")
