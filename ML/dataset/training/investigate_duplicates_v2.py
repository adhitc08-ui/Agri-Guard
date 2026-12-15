"""Triage pHash pairs with ORB homography/SSIM and ImageNet MobileNet embeddings.

Only geometrically verified same-photo pairs become duplicate edges. Weak pairs are
not merged transitively; a separate CSV keeps only unresolved judgment cases.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[3]
V1 = ROOT / "ML" / "dataset" / "processed" / "pretrain_v1"
OUT = ROOT / "ML" / "dataset" / "processed" / "pretrain_v2"
PAIR_FILE = V1 / "duplicate_candidate_investigation.csv"
MANIFEST = ROOT / "ML" / "dataset" / "processed" / "clean_manifest.csv"


def load_rgb(path: str, max_side: int = 640) -> np.ndarray:
    with Image.open(path) as source:
        im = ImageOps.exif_transpose(source).convert("RGB")
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return np.asarray(im)


def structural_similarity(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    a = a.astype(np.float32) / 255.0
    b = b.astype(np.float32) / 255.0
    mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)
    var_a = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a * mu_a
    var_b = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b * mu_b
    cov = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2) + 1e-12)
    safe = cv2.erode(mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    if int(safe.sum()) < 200:
        safe = mask > 0
    return float(score[safe].mean()) if safe.any() else 0.0


def pair_evidence(path_a: str, path_b: str, rgb_cache: dict, orb_cache: dict) -> dict:
    for path in (path_a, path_b):
        if path not in rgb_cache:
            rgb_cache[path] = load_rgb(path)
        if path not in orb_cache:
            gray = cv2.cvtColor(rgb_cache[path], cv2.COLOR_RGB2GRAY)
            detector = cv2.ORB_create(nfeatures=1800, scaleFactor=1.2, nlevels=8, fastThreshold=10)
            orb_cache[path] = detector.detectAndCompute(gray, None)
    a, b = rgb_cache[path_a], rgb_cache[path_b]
    kp_a, des_a = orb_cache[path_a]
    kp_b, des_b = orb_cache[path_b]
    if des_a is None or des_b is None or len(des_a) < 2 or len(des_b) < 2:
        return {"orb_keypoints_1": len(kp_a), "orb_keypoints_2": len(kp_b), "ratio_matches": 0,
                "homography_inliers": 0, "inlier_ratio": 0.0, "overlap_fraction": 0.0, "aligned_ssim": 0.0}
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw = matcher.knnMatch(des_a, des_b, k=2)
    good = [m for pair in raw if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
    base = {"orb_keypoints_1": len(kp_a), "orb_keypoints_2": len(kp_b), "ratio_matches": len(good),
            "homography_inliers": 0, "inlier_ratio": 0.0, "overlap_fraction": 0.0, "aligned_ssim": 0.0}
    if len(good) < 8:
        return base
    src = np.float32([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    h, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.5, maxIters=3000, confidence=0.995)
    if h is None or mask is None:
        return base
    inliers = int(mask.ravel().sum())
    hb, wb = b.shape[:2]
    ha, wa = a.shape[:2]
    valid = np.ones((ha, wa), dtype=np.uint8) * 255
    warped_mask = cv2.warpPerspective(valid, h, (wb, hb), flags=cv2.INTER_NEAREST)
    overlap = float((warped_mask > 0).sum() / max(1, min(ha * wa, hb * wb)))
    warped = cv2.warpPerspective(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), h, (wb, hb))
    gray_b = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    base.update({"homography_inliers": inliers, "inlier_ratio": inliers / len(good),
                 "overlap_fraction": min(overlap, 1.0), "aligned_ssim": structural_similarity(warped, gray_b, warped_mask)})
    return base


def embeddings(paths: list[str], batch_size: int = 32) -> dict[str, np.ndarray]:
    import torch
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT).eval()
    features = model.features.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = {}
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            block = paths[start:start + batch_size]
            # Match AgriGuard's aspect-preserving deployment preprocessing.
            images = []
            for p in block:
                with Image.open(p) as opened:
                    im = ImageOps.exif_transpose(opened).convert("RGB")
                im.thumbnail((224, 224), Image.Resampling.LANCZOS)
                canvas = Image.new("RGB", (224, 224), (127, 127, 127))
                canvas.paste(im, ((224-im.width)//2, (224-im.height)//2))
                images.append(np.asarray(canvas, dtype=np.uint8))
            x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            z = torch.nn.functional.adaptive_avg_pool2d(features(x), 1).flatten(1)
            z = torch.nn.functional.normalize(z, dim=1).cpu().numpy()
            out.update({p: z[i] for i, p in enumerate(block)})
            print(f"embeddings: {min(start+len(block),len(paths))}/{len(paths)}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--pairs", type=Path, default=PAIR_FILE)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with args.manifest.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    meta = {r["image_path"].casefold(): r for r in records}
    with args.pairs.open(encoding="utf-8-sig", newline="") as f:
        source_pairs = list(csv.DictReader(f))
    pairs = []
    for r in source_pairs:
        a, b = r["image_1"], r["image_2"]
        if a.casefold() in meta and b.casefold() in meta:
            pairs.append((a, b, meta[a.casefold()], meta[b.casefold()]))
    paths = sorted({p for a, b, _, _ in pairs for p in (a, b)}, key=str.casefold)
    rgb_cache, orb_cache = {}, {}
    rows = []
    for i, (a, b, ma, mb) in enumerate(pairs, 1):
        ph = pair_evidence(a, b, rgb_cache, orb_cache)
        rows.append({"image_1": a, "label_1": ma["label"], "source_1": ma["source"],
                     "image_2": b, "label_2": mb["label"], "source_2": mb["source"],
                     "cross_label": ma["label"] != mb["label"], **ph})
        if i % 500 == 0: print(f"geometry: {i}/{len(pairs)}", flush=True)
    os.environ.setdefault("TORCH_HOME", str(ROOT / "ML" / ".torch_cache"))
    emb = embeddings(paths)
    for r in rows:
        a, b = r["image_1"], r["image_2"]
        r["embedding_cosine"] = float(np.dot(emb[a], emb[b]))
        geometric = (r["homography_inliers"] >= 12 and r["inlier_ratio"] >= .50 and
                     r["overlap_fraction"] >= .30 and r["aligned_ssim"] >= .84)
        related = (r["homography_inliers"] >= 7 and r["inlier_ratio"] >= .30) or r["embedding_cosine"] >= .985
        if geometric:
            r["evidence_class"] = "VERIFIED_SAME_PHOTO"
            r["review_priority"] = "NONE_CONFIRMED"
        elif related:
            r["evidence_class"] = "PROBABLE_RELATED_PHOTOGRAPHS"
            r["review_priority"] = "HIGH" if r["cross_label"] else "MEDIUM"
        elif r["cross_label"] and (r["embedding_cosine"] >= .92 or r["homography_inliers"] >= 4):
            r["evidence_class"] = "UNRESOLVED_POSSIBLE_RELATION"
            r["review_priority"] = "HIGH"
        elif r["embedding_cosine"] >= .90 or r["homography_inliers"] >= 3:
            r["evidence_class"] = "UNRESOLVED_POSSIBLE_RELATION"
            r["review_priority"] = "LOW"
        else:
            r["evidence_class"] = "PHASH_COLLISION_LIKELY_DISTINCT_PHOTOS"
            r["review_priority"] = "NONE_LOW_EVIDENCE"
        r["recommended_action"] = {
            "VERIFIED_SAME_PHOTO": "Keep duplicate members in one group; if labels differ, expert-adjudicate before use.",
            "PROBABLE_RELATED_PHOTOGRAPHS": "Do not use as separate evaluation examples; human check only if the pair can affect a class label or split.",
            "UNRESOLVED_POSSIBLE_RELATION": "Compare originals and capture provenance; do not auto-merge or relabel.",
            "PHASH_COLLISION_LIKELY_DISTINCT_PHOTOS": "No manual review prioritized; retain as independent records unless later provenance contradicts.",
        }[r["evidence_class"]]
    fields = list(rows[0]) if rows else []
    with (args.output_dir / "duplicate_evidence_v2.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    queue = [r for r in rows if r["review_priority"] in {"HIGH", "MEDIUM", "LOW"}]
    with (args.output_dir / "duplicate_human_review_queue_v2.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(queue)
    # Complete-link merging: every cross-pair must be independently verified.
    verified = {(r["image_1"].casefold(), r["image_2"].casefold()) for r in rows if r["evidence_class"] == "VERIFIED_SAME_PHOTO"}
    verified |= {(b, a) for a, b in list(verified)}
    groups: list[set[str]] = []
    for r in rows:
        if r["evidence_class"] != "VERIFIED_SAME_PHOTO": continue
        a, b = r["image_1"], r["image_2"]
        touched = [g for g in groups if a in g or b in g]
        proposed = {a, b}.union(*touched) if touched else {a, b}
        members = sorted(proposed, key=str.casefold)
        if all((members[i].casefold(), members[j].casefold()) in verified for i in range(len(members)) for j in range(i+1, len(members))):
            groups = [g for g in groups if g not in touched]
            groups.append(set(members))
    group_rows = []
    for n, group in enumerate(groups, 1):
        members = sorted(group, key=str.casefold)
        for p in members:
            m = meta[p.casefold()]
            group_rows.append({"duplicate_group_id": f"verified-v2-{n:04d}", "image_path": p,
                               "label": m["label"], "source": m["source"],
                               "membership_evidence": "Pairwise ORB homography + overlap + aligned SSIM thresholds"})
    with (args.output_dir / "verified_duplicate_groups_v2.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["duplicate_group_id", "image_path", "label", "source", "membership_evidence"])
        w.writeheader(); w.writerows(group_rows)
    summary = {"input_candidate_pairs": len(rows), "verified_same_photo_pairs": sum(r["evidence_class"] == "VERIFIED_SAME_PHOTO" for r in rows),
               "probable_related_pairs": sum(r["evidence_class"] == "PROBABLE_RELATED_PHOTOGRAPHS" for r in rows),
               "unresolved_pairs": sum(r["evidence_class"] == "UNRESOLVED_POSSIBLE_RELATION" for r in rows),
               "likely_distinct_pairs": sum(r["evidence_class"] == "PHASH_COLLISION_LIKELY_DISTINCT_PHOTOS" for r in rows),
               "cross_label_candidates": sum(bool(r["cross_label"]) for r in rows), "human_review_queue": len(queue),
               "verified_group_count": len(groups), "verified_group_member_records": len(group_rows),
               "embedding_model": "torchvision MobileNetV3-Small ImageNet DEFAULT, pooled features, cosine similarity",
               "geometry": "ORB ratio test, RANSAC homography, overlap, aligned grayscale SSIM; thresholds are operational triage criteria, not disease verification"}
    (args.output_dir / "duplicate_evidence_summary_v2.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
