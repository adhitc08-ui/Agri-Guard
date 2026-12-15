import pandas as pd
import os
import random
from PIL import Image, ImageStat

MANIFEST = "ML/dataset/processed/clean_manifest.csv"

OUTPUT = "ML/dataset/processed/minority_samples"

MIN_IMAGES = 100

os.makedirs(OUTPUT, exist_ok=True)

df = pd.read_csv(MANIFEST)

counts = df["label"].value_counts()

minority_labels = counts[counts <= MIN_IMAGES].index.tolist()

print(f"Found {len(minority_labels)} minority classes.")

for label in minority_labels:

    print(f"\nInspecting: {label}")

    subset = df[df["label"] == label]

    sample_size = min(10, len(subset))

    samples = subset.sample(n=sample_size, random_state=42)

    safe_name = label.replace(" ", "_").replace("-", "")

    class_folder = os.path.join(OUTPUT, safe_name)

    os.makedirs(class_folder, exist_ok=True)

    for index, row in enumerate(samples.itertuples()):

        image_path = row.image_path

        if not os.path.isfile(image_path):
            print("Missing:", image_path)
            continue

        try:
            with Image.open(image_path) as image:

                image.verify()

            with Image.open(image_path) as image:

                image = image.convert("RGB")

                width, height = image.size

                brightness = sum(ImageStat.Stat(image).mean) / 3

                destination = os.path.join(class_folder, f"sample_{index + 1}.jpg")

                image.save(destination)

                print(
                    f"Sample {index + 1}: "
                    f"{width}x{height}, "
                    f"Brightness={brightness:.2f}"
                )

        except Exception as error:

            print("Invalid image:", image_path)
            print("Error:", error)

print("\nInspection completed.")

print("Samples saved to:", OUTPUT)
