from pathlib import Path
import csv

# --------------------------------------------------
# DATASET LOCATIONS
# --------------------------------------------------

ICAR_ROOT = Path(r"datasets\Icar\Rice_and_Maize_Dataset")

MULTICROP_ROOT = Path(
    r"datasets\15 Crops\15 Crop 45 Disease and Healthy Leaf dataset\15 Crop 45 Disease and Healthy Leaf dataset"
)

# Output location
PROJECT_ROOT = Path(__file__).resolve().parents[3]

OUTPUT_FILE = PROJECT_ROOT / "ML" / "dataset" / "processed" / "disease_manifest.csv"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# --------------------------------------------------
# MULTICROP DATASET LABEL MAPPING
# --------------------------------------------------

MULTICROP_LABELS = {
    "healthy_tomato": ("Tomato", "Healthy"),
    "leaf blight_tomato": ("Tomato", "Leaf Blight"),
    "septoria leaf spot_tomato": ("Tomato", "Septoria Leaf Spot"),
    "potato healthy": ("Potato", "Healthy"),
    "potato early_blight": ("Potato", "Early Blight"),
    "potato late_blight": ("Potato", "Late Blight"),
    "rice___healthy": ("Rice", "Healthy"),
    "rice___brown_spot": ("Rice", "Brown Spot"),
    "rice___leaf_blast": ("Rice", "Leaf Blast"),
    "wheat___healthy": ("Wheat", "Healthy"),
    "wheat___brown_rust": ("Wheat", "Brown Rust"),
    "wheat___yellow_rust": ("Wheat", "Yellow Rust"),
    "healthy_maize": ("Maize", "Healthy"),
    "maize leaf spot": ("Maize", "Leaf Spot"),
    "maize streak virus": ("Maize", "Streak Virus"),
    "cotton healthy leaf": ("Cotton", "Healthy"),
    "cotton bacterial blight": ("Cotton", "Bacterial Blight"),
    "cotton curl virus": ("Cotton", "Curl Virus"),
}

# --------------------------------------------------
# ICAR DATASET LABEL MAPPING
# --------------------------------------------------

ICAR_LABELS = {
    "01_Bacterial_leaf_blight": "Bacterial Leaf Blight",
    "02_Brown_spot": "Brown Spot",
    "03_False_smut": "False Smut",
    "04_leaf_sheath_blight": "Leaf Sheath Blight",
    "01_maydis_leaf_blight": "Maydis Leaf Blight",
    "02_turcicum_leaf_blight": "Turcicum Leaf Blight",
    "03_curvularia_leaf_spot": "Curvularia Leaf Spot",
    "04_sorghum_downy_mildew": "Sorghum Downy Mildew",
}


# --------------------------------------------------
# HELPER FUNCTION
# --------------------------------------------------


def get_images(folder):
    if not folder.exists():
        return []

    return [
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def add_record(records, image_path, crop, disease, source):
    records.append(
        {
            "image_path": str(image_path.resolve()),
            "crop": crop,
            "disease": disease,
            "label": f"{crop} - {disease}",
            "source": source,
        }
    )


# --------------------------------------------------
# BUILD MANIFEST
# --------------------------------------------------


def build_manifest():
    records = []

    # MULTICROP DATASET
    print("Reading 15-crop dataset...")

    for folder in MULTICROP_ROOT.iterdir():
        if not folder.is_dir():
            continue

        category = folder.name.strip().lower()

        if category not in MULTICROP_LABELS:
            continue

        crop, disease = MULTICROP_LABELS[category]

        for image_path in get_images(folder):
            add_record(records, image_path, crop, disease, "15_Crop_Dataset")

    # ICAR RICE DATASET
    print("Reading ICAR rice dataset...")

    rice_root = ICAR_ROOT / "Rice"

    rice_healthy = rice_root / "Healthy"

    for image_path in get_images(rice_healthy):
        add_record(records, image_path, "Rice", "Healthy", "ICAR")

    rice_disease = rice_root / "Disease"

    for folder in rice_disease.iterdir():
        if not folder.is_dir():
            continue

        disease = ICAR_LABELS.get(folder.name)

        if disease is None:
            continue

        for image_path in get_images(folder):
            add_record(records, image_path, "Rice", disease, "ICAR")

    # ICAR MAIZE DATASET
    print("Reading ICAR maize dataset...")

    maize_root = ICAR_ROOT / "Maize"

    maize_healthy = maize_root / "Healthy"

    for image_path in get_images(maize_healthy):
        add_record(records, image_path, "Maize", "Healthy", "ICAR")

    maize_disease = maize_root / "Disease"

    for folder in maize_disease.iterdir():
        if not folder.is_dir():
            continue

        disease = ICAR_LABELS.get(folder.name)

        if disease is None:
            continue

        for image_path in get_images(folder):
            add_record(records, image_path, "Maize", disease, "ICAR")

    # SAVE CSV
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file, fieldnames=["image_path", "crop", "disease", "label", "source"]
        )

        writer.writeheader()
        writer.writerows(records)

    # SUMMARY
    print("\n========== MANIFEST SUMMARY ==========")
    print(f"Total images: {len(records)}")

    crop_counts = {}

    for record in records:
        crop = record["crop"]
        crop_counts[crop] = crop_counts.get(crop, 0) + 1

    for crop, count in sorted(crop_counts.items()):
        print(f"{crop}: {count}")

    print("\nManifest saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    build_manifest()
