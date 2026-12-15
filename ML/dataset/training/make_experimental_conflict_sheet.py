"""Render focused cross-label pairs for manual photo-identity adjudication."""
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[3]
V2 = ROOT / "ML" / "dataset" / "processed" / "pretrain_v2"
OUT = ROOT / "ML" / "dataset" / "processed" / "experimental_v1"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (V2 / "duplicate_evidence_v2.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    keep = []
    for row in rows:
        if row["cross_label"].casefold() != "true":
            continue
        if row["evidence_class"] not in {"HIGH_CONFIDENCE_GEOMETRIC_PHOTO_RELATION", "PROBABLE_RELATED_PHOTOGRAPHS"}:
            continue
        labels = row["label_1"] + " " + row["label_2"]
        if not any(x in labels for x in ("Cotton - Curl Virus", "Cotton - Healthy", "Tomato - Leaf Blight", "Tomato - Septoria Leaf Spot", "Rice - Brown Spot", "Rice - Healthy")):
            continue
        keep.append(row)
    keep.sort(key=lambda r: (r["evidence_class"], r["label_1"], r["image_1"], r["image_2"]))
    with (OUT / "cross_label_pair_review_v1.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["evidence_class", "image_1", "label_1", "image_2", "label_2", "homography_inliers", "inlier_ratio", "overlap_fraction", "aligned_ssim", "embedding_cosine", "manual_visual_identity_decision"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in keep:
            w.writerow({**{k: r.get(k, "") for k in fields if k != "manual_visual_identity_decision"}, "manual_visual_identity_decision": "PENDING_MANUAL_REVIEW"})
    cols, cell_w, cell_h, img_h = 2, 620, 315, 240
    sheet = Image.new("RGB", (cols * cell_w, ((len(keep) + cols - 1) // cols) * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(keep):
        x, y = (i % cols) * cell_w, (i // cols) * cell_h
        title = f"{i+1}. {row['evidence_class']} | {row['label_1']} <> {row['label_2']}"
        draw.text((x + 5, y + 3), title[:105], fill="black")
        for j, key in enumerate(("image_1", "image_2")):
            path = Path(row[key])
            try:
                with Image.open(path) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    im.thumbnail((300, img_h))
                    px = x + 5 + j * 305 + (300 - im.width) // 2
                    sheet.paste(im, (px, y + 22 + (img_h - im.height) // 2))
            except Exception as exc:
                draw.text((x + 5 + j * 305, y + 110), f"Cannot load {path.name}: {exc}", fill="red")
            draw.text((x + 5 + j * 305, y + img_h + 25), path.name[:48], fill="black")
        scores = f"inliers={row['homography_inliers']} ratio={row['inlier_ratio']} overlap={row['overlap_fraction']} SSIM={row['aligned_ssim']} cosine={row['embedding_cosine']}"
        draw.text((x + 5, y + img_h + 45), scores, fill="black")
    sheet.save(OUT / "cross_label_pair_review_v1.jpg", quality=92)
    print(f"Rendered {len(keep)} cross-label pairs for manual review")


if __name__ == "__main__":
    main()
