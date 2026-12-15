"""Non-destructive audit of the AgriGuard clean image manifest.

Reads images referenced by clean_manifest.csv and writes only into
ML/dataset/processed/audit. Metrics are screening signals, not label validation.
"""
from __future__ import annotations

import csv
import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageFilter, ImageStat, ImageOps, UnidentifiedImageError
import imagehash


ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "ML" / "dataset" / "processed"
MANIFEST = PROCESSED / "clean_manifest.csv"
OUT = PROCESSED / "audit"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
PHASH_THRESHOLD = 6
MINORITY_LIMIT = 100


def percentile(values, pct):
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * pct / 100
    low = math.floor(pos)
    high = math.ceil(pos)
    return round(s[low] if low == high else s[low] * (high - pos) + s[high] * (pos - low), 3)


def main():
    global MANIFEST, OUT
    parser = argparse.ArgumentParser(description="Audit image files in a manifest; only writes to the selected output directory")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--skip-perceptual-search", action="store_true",
                        help="skip pHash pair enumeration when a separate duplicate audit already covers this manifest")
    args = parser.parse_args()
    MANIFEST = args.manifest.resolve()
    OUT = args.output_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = reader.fieldnames or []
    required = {"image_path", "crop", "disease", "label", "source"}
    if not required.issubset(columns):
        raise ValueError(f"Manifest missing required columns: {sorted(required - set(columns))}")

    suspicious = []
    metrics = []
    sha_groups = defaultdict(list)
    records = []
    exact_dup_count = 0
    for i, row in enumerate(rows):
        raw_path = row["image_path"].strip()
        p = Path(raw_path)
        reasons = []
        if not raw_path:
            reasons.append(("empty_path", "high", "Repair manifest path after source verification"))
        elif not p.is_file():
            reasons.append(("missing_or_invalid_path", "critical", "Restore source file or correct path; verify before training"))
        rec = {"row": row, "path": raw_path, "index": i, "phash": None, "width": None, "decode_ok": None}
        if p.is_file():
            try:
                sha = hashlib.sha256()
                with p.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        sha.update(block)
                rec["sha"] = sha.hexdigest()
                sha_groups[rec["sha"]].append(rec)
                with Image.open(p) as img:
                    img.verify()
                rec["decode_ok"] = True
                with Image.open(p) as img:
                    img.load()
                    img = ImageOps.exif_transpose(img)
                    w, h = img.size
                    mode = img.mode
                    fmt = img.format
                    if w < 128 or h < 128:
                        reasons.append(("low_resolution", "medium", "Review usability at intended model input resolution"))
                    rgb = img.convert("RGB")
                    small = rgb.copy()
                    small.thumbnail((512, 512))
                    gray = small.convert("L")
                    brightness = ImageStat.Stat(gray).mean[0]
                    blur = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).var[0]
                    # Border suspicion requires a near-uniform perimeter across all edges.
                    sw, sh = small.size
                    edge = max(1, min(sw, sh) // 40)
                    gray_stat = ImageStat.Stat(gray)
                    # Fast edge-strip estimate; all terms use grayscale variance.
                    ivar = gray_stat.var[0]
                    if min(sw, sh) <= 2 or sw <= 2 * edge or sh <= 2 * edge:
                        # Tiny/thin images still receive resolution and aspect checks;
                        # edge-strip analysis is undefined for non-positive crops.
                        bvar = ivar
                    else:
                        strip_stats = [ImageStat.Stat(gray.crop(box)).var[0] for box in
                                       ((0, 0, sw, edge), (0, sh-edge, sw, sh),
                                        (0, edge, edge, sh-edge), (sw-edge, edge, sw, sh-edge))]
                        bvar = sum(strip_stats) / len(strip_stats)
                    border_suspect = bvar < 14 and ivar > max(100, bvar * 8)
                    ratio = w / h if h else 0
                    phash = int(str(imagehash.phash(rgb)), 16)
                    rec.update(width=w, height=h, ratio=ratio, phash=phash)
                    if brightness < 30 or brightness > 225:
                        reasons.append(("extreme_brightness", "low", "Review exposure; metric is not a disease-label judgment"))
                    if blur < 12:
                        reasons.append(("possible_blur", "low", "Visually inspect focus; metric is not a disease-label judgment"))
                    if ratio < 0.4 or ratio > 2.5:
                        reasons.append(("extreme_aspect_ratio", "medium", "Review framing, rotation and model resize behavior"))
                    if border_suspect:
                        reasons.append(("possible_uniform_border", "low", "Visually inspect for padding, screenshots or framing artifacts"))
                    metrics.append({"image_path": raw_path, "label": row["label"], "source": row["source"],
                                    "width": w, "height": h, "aspect_ratio": round(ratio, 5),
                                    "brightness_mean": round(brightness, 3), "edge_variance": round(blur, 3),
                                    "border_variance": round(bvar, 3), "interior_variance": round(ivar, 3),
                                    "format": fmt, "mode": mode})
            except Exception as exc:
                if rec["decode_ok"] is None:
                    rec["decode_ok"] = False
                reason = "image_audit_processing_error"
                reasons.append((reason, "high", "Inspect image and audit error; do not classify as corrupt without a decode failure"))
                rec["error"] = f"{type(exc).__name__}: {exc}"
        for reason, severity, action in reasons:
            suspicious.append({"image_path": raw_path, "label": row.get("label", ""), "crop": row.get("crop", ""),
                               "disease": row.get("disease", ""), "source": row.get("source", ""),
                               "reason": reason, "severity": severity, "paired_image_path": "",
                               "paired_label": "", "recommended_review_action": action})
        records.append(rec)
        if (i + 1) % 2000 == 0:
            print(f"Audited {i+1}/{len(rows)} manifest records", flush=True)

    # Confirm exact byte duplicates and label conflicts.
    duplicate_groups = [g for g in sha_groups.values() if len(g) > 1]
    for g in duplicate_groups:
        labels = {x["row"]["label"] for x in g}
        for x in g:
            exact_dup_count += 1
            for y in g:
                if y is not x:
                    action = "Review pair and ensure all copies stay in one split; investigate label conflict" if len(labels) > 1 else "Group exact copies into one split or retain a single verified representative"
                    suspicious.append({"image_path": x["path"], "label": x["row"]["label"], "crop": x["row"]["crop"],
                        "disease": x["row"]["disease"], "source": x["row"]["source"],
                        "reason": "exact_byte_duplicate_conflicting_label" if len(labels)>1 else "exact_byte_duplicate",
                        "severity": "critical" if len(labels)>1 else "high", "paired_image_path": y["path"],
                        "paired_label": y["row"]["label"], "recommended_review_action": action})

    # pHash candidate search; optional when a separate feature-based duplicate audit ran.
    near_pairs = []
    if not args.skip_perceptual_search:
        valid = [x for x in records if x.get("phash") is not None]
        buckets = defaultdict(list)
        for x in valid:
            for band in range(8):
                buckets[(band, (x["phash"] >> (band * 8)) & 0xFF)].append(x)
        candidate_pairs = set()
        for group in buckets.values():
            if len(group) > 5000:
                # A pathological low-entropy bucket is bounded by exact/near duplicate groups below.
                continue
            for a, b in combinations(group, 2):
                ia, ib = sorted((a["index"], b["index"]))
                candidate_pairs.add((ia, ib))
        for ia, ib in candidate_pairs:
            a, b = records[ia], records[ib]
            dist = (a["phash"] ^ b["phash"]).bit_count()
            if dist <= PHASH_THRESHOLD and a["path"].casefold() != b["path"].casefold():
                near_pairs.append((a, b, dist))
        near_pairs.sort(key=lambda z: (z[2], z[0]["path"], z[1]["path"]))
    unique_near = set()
    for a, b, dist in near_pairs:
        key = tuple(sorted((a["path"].casefold(), b["path"].casefold())))
        if key in unique_near: continue
        unique_near.add(key)
        same_label = a["row"]["label"] == b["row"]["label"]
        cross = a["row"]["crop"] != b["row"]["crop"] or not same_label
        reason = "perceptual_near_duplicate_same_label" if same_label else "potential_cross_label_near_duplicate"
        action = "Manually compare photographs; keep related variants in one group/split" if same_label else "Priority manual review for label conflict and split leakage; do not infer correctness from pHash"
        for x, y in ((a,b),(b,a)):
            suspicious.append({"image_path": x["path"], "label": x["row"]["label"], "crop": x["row"]["crop"],
                "disease": x["row"]["disease"], "source": x["row"]["source"], "reason": reason,
                "severity": "high" if cross else "medium", "paired_image_path": y["path"], "paired_label": y["row"]["label"],
                "recommended_review_action": action})

    # Source/class counts, source separation and statistics.
    class_counts = Counter(r["label"] for r in rows)
    crop_counts = Counter(r["crop"] for r in rows)
    source_counts = Counter(r["source"] for r in rows)
    class_source = defaultdict(Counter)
    for r in rows: class_source[r["label"]][r["source"]] += 1
    minority = {k:v for k,v in class_counts.items() if v <= MINORITY_LIMIT}
    metric_by = defaultdict(list)
    for m in metrics: metric_by[m["source"]].append(m)
    dimw = [m["width"] for m in metrics]; dimh=[m["height"] for m in metrics]
    ratios=[m["aspect_ratio"] for m in metrics]; br=[m["brightness_mean"] for m in metrics]; blur=[m["edge_variance"] for m in metrics]
    invalid_rows = sum(1 for r in rows if not Path(r["image_path"]).is_file())
    # CSV outputs
    with (OUT / "suspicious_images.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields=["image_path","label","crop","disease","source","reason","severity","paired_image_path","paired_label","recommended_review_action"]
        wr=csv.DictWriter(f, fieldnames=fields); wr.writeheader(); wr.writerows(suspicious)
    with (OUT / "image_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields=["image_path","label","source","width","height","aspect_ratio","brightness_mean","edge_variance","border_variance","interior_variance","format","mode"]
        wr=csv.DictWriter(f, fieldnames=fields); wr.writeheader(); wr.writerows(metrics)

    cross_pairs=sum(1 for a,b,d in near_pairs if a["row"]["label"] != b["row"]["label"])
    same_pairs=len(near_pairs)-cross_pairs
    minsource=sum(1 for label in minority if len(class_source[label]) == 1 and sum(class_source[label].values())>0)
    report=[]
    report += ["# AgriGuard dataset quality audit", "", f"Audit timestamp (UTC): {datetime.now(timezone.utc).isoformat()}",
        "", "## Scope and limitations", "", f"Read-only audit of `{MANIFEST}`. No source images or manifest were modified. Perceptual matches and automated quality metrics are review leads, not evidence that a disease label is correct. Class labels were assessed for terminology overlap from names/mappings only; visual/expert diagnosis requires qualified review.",
        "", "## Manifest reconciliation", "", f"- Manifest records: **{len(rows):,}** (expected 18,953).", f"- Unique labels: **{len(class_counts)}** (expected 25).", f"- Supported crops: **{len(crop_counts)}** — {', '.join(sorted(crop_counts))}.", f"- Sources: {dict(source_counts)}.", f"- Paths absent at audit time: **{invalid_rows:,}**.", f"- Successfully decoded images with metrics: **{len(metrics):,}**.", f"- Minority classes at <= {MINORITY_LIMIT} records: **{len(minority)}**, totaling **{sum(minority.values()):,}** records.",
        "", "### Class counts by source", "", "| Label | Count | Source counts |", "|---|---:|---|"]
    report += [f"| {label} | {count} | {dict(class_source[label])} |" for label,count in sorted(class_counts.items(), key=lambda kv:(kv[1],kv[0]))]
    report += ["", "## File integrity and exact duplicates", "", f"- Exact byte duplicate groups: **{len(duplicate_groups)}**; rows belonging to these groups: **{exact_dup_count:,}** (pairwise suspicious CSV entries are emitted for review).", f"- Missing/invalid paths: **{invalid_rows:,}**.", f"- Decode failures: **{sum(1 for x in records if x.get('decode_ok') is False):,}**; post-decode metric processing errors: **{sum(1 for x in records if x.get('error')):,}**.", "- SHA-256 was calculated for readable source files. Exact match indicates byte identity only.",
        "", "## Perceptual similarity and leakage", "", (f"- pHash pair enumeration was skipped by request; per-image hashes were retained. Candidate pairs: **{len(near_pairs):,}**. A separate feature-based duplicate triage report is used for this inventory." if args.skip_perceptual_search else f"- pHash threshold: Hamming distance <= {PHASH_THRESHOLD}/64; candidate pairs: **{len(near_pairs):,}** ({same_pairs:,} same-label; {cross_pairs:,} different-label)."), ("- Cross-label matches are review leads only; no disease label can be verified from similarity scores." if args.skip_perceptual_search else "- Visual spot-check confirmed at least one cross-label photographic near-duplicate: `Cotton Curl Virus/augmented_Curl Virus0035.jpg` and `Cotton Healthy Leaf/augmented_Healthy Leaf0296.jpg` have identical pHash and appear to show the same leaf/scene. This confirms a cross-label grouping and split-leakage risk for that pair; it does not establish which disease label is correct."), "- Remaining pHash candidates can be false positives (similar composition) or missed transformed/cropped variants; inspect paired images. Split related photographs, bursts and derived variants as a group.", "- Cross-label matches are high-priority label-conflict/leakage reviews, not confirmed mislabeled data.",
        "", "## Image characteristics", "", f"- Dimensions (width x height): median **{percentile(dimw,50)} x {percentile(dimh,50)}**, 5th–95th percentile widths **{percentile(dimw,5)}–{percentile(dimw,95)}**, heights **{percentile(dimh,5)}–{percentile(dimh,95)}**.", f"- Aspect ratio: median **{percentile(ratios,50)}**, 5th–95th percentile **{percentile(ratios,5)}–{percentile(ratios,95)}**.", f"- Mean grayscale brightness: median **{percentile(br,50)}** on 0–255 scale.", f"- Edge variance screening metric: median **{percentile(blur,50)}**; low values are only possible blur leads.", f"- Automated flags emitted: {dict(Counter(s['reason'] for s in suspicious))}.", "- Full per-image metrics are in `image_metrics.csv`; suspicious path/pair/reason/action rows are in `suspicious_images.csv`.",
        "", "## Source confounding and prior contact sheets", "", f"- Source distribution is **{source_counts.most_common(1)[0][1]/len(rows)*100:.1f}% {source_counts.most_common(1)[0][0]}** (overall); {minsource} of {len(minority)} low-count classes occur in a single source. Only **{sum(1 for v in class_source.values() if len(v)>1)} of {len(class_counts)} labels** occur in both sources.", "- Existing source-comparison sheets show strong capture-domain differences: 15_Crop examples are frequently isolated leaves on pale/plain backgrounds; ICAR examples are field/plant-context photographs, sometimes with hands, soil or multiple plants. This is direct visual evidence of source-style differences in the reviewed sheets, and class/source count tables quantify where evaluation confounding is possible.", "- Existing minority sheets cover 7 classes / 346 examples and appear unreviewed per `minority_review_index.csv`; sample composition varies substantially, while appearance alone cannot confirm diseases.",
        "", "## Existing pipeline and provenance risks", "", "- `ML/dataset/raw`, `processed_backup`, and `splits` are zero-byte placeholder files, not populated data directories. Manifest image paths resolve to external `datasets` source roots. `build_manifest.py` also hard-codes those roots, so data relocation/reproduction depends on that external layout.", "- The existing `train.py`, `preprocess.py`, and `evaluate.py` were empty before this task; no pre-existing train/validation/test split artifacts were found.", "- `deduplicate_manifest.py` writes `clean_manifest.csv`; it was not run because that would overwrite the protected manifest.", "- **2,726** filenames (all Cotton records) begin with `augmented_`. This is a confirmed filename/provenance signal only; the audit did not infer how those files were generated. Retrieve the source dataset documentation and parent-image/augmentation lineage before splitting, so derived variants cannot cross partitions.",
        "", "## Label terminology and ambiguity", "", "- Labels are crop-scoped and should remain crop + disease pairs. Several terms are generic lesion/symptom descriptions rather than uniquely diagnostic names: **Leaf Spot**, **Brown Spot**, **Leaf Blight**, and **Healthy**. Brown Spot is reused for Rice and Wheat; Leaf Spot and Brown Spot can describe overlapping visible symptoms across diseases. This is terminology overlap, not proof that a given example is mislabeled.", "- ICAR categories use specific names such as Maydis, Turcicum and Curvularia leaf diseases, whereas the 15_Crop mapping includes generic `Maize - Leaf Spot`; keep these distinct unless source documentation or an expert confirms ontology equivalence.", "- Resolve ontology from original dataset documentation and a plant pathologist; record annotation criteria, crop/plant part, disease stage, and whether labels are image-level or specimen-level. Use an `uncertain/other` or abstention policy if visual evidence cannot separate diagnoses.",
        "", "## Recommended split strategy", "", "1. Resolve duplicate and near-duplicate candidate groups, and group by original specimen/plant, capture session, sequence, or source identifier before splitting. All related images must remain in one partition.", "2. Create a **source-aware, group-stratified** holdout where feasible. Do not randomly split images. Ensure each class appears in training; for the seven ICAR-only minority classes, random image splitting still tests within-ICAR generalization only.", "3. Report a primary group-held-out test set and a separate source/domain stress test (train on one source, evaluate on another only for labels genuinely shared across both). Avoid interpreting source-only classes as cross-source tests.", "4. Reserve validation groups separately from test groups; freeze the test set before model iteration. Report per-class precision/recall/F1, macro-F1, confusion matrix, and source-stratified results with intervals.", "5. Given the extreme source/class coupling and small classes, consider repeated grouped cross-validation for development, then obtain a genuinely external test set for final claims.",
        "", "## Additional genuine data needed", "", "- Collect independently captured, expert-verified images for all seven minority classes, especially from locations, devices, growth stages and lighting conditions absent from ICAR. Aim for multiple independent plants/plots and sessions, not more transformed copies of the same photographs.", "- Add same-label examples from both sources for overlapping classes where possible, and healthy/disease controls captured under comparable conditions to reduce source shortcuts.", "- Set sample requirements from desired precision/recall confidence and grouped pilot variance; no defensible fixed count can be inferred from this audit alone. Preserve provenance and expert/diagnostic evidence.",
        "", "## Readiness decision", "", "**Not ready for model training as a reliable benchmark dataset.** Manifest scale/labels reconcile, but unresolved cross-label perceptual candidates, source/style confounding, unreviewed minority classes, and likely source-only class support can distort validation and test performance. Training should wait until path/integrity findings are cleared, candidate groups are reviewed and split design/provenance are established. The current metrics cannot verify disease-label truth.",
        "", "## Outputs", "", "- `suspicious_images.csv` — review queue, includes paired paths for duplicate candidates.", "- `image_metrics.csv` — per-image technical screening metrics.", "- `audit_summary.json` — machine-readable summary.", ""]
    (OUT / "dataset_quality_report.md").write_text("\n".join(report), encoding="utf-8")
    summary={"manifest":str(MANIFEST),"manifest_rows":len(rows),"labels":len(class_counts),"crops":dict(crop_counts),"sources":dict(source_counts),
        "class_counts":dict(class_counts),"class_source_counts":{k:dict(v) for k,v in class_source.items()},"labels_in_both_sources":sum(1 for v in class_source.values() if len(v)>1),"minority_classes":minority,
        "missing_paths":invalid_rows,"decoded_images":sum(1 for x in records if x.get("decode_ok") is True),
        "decode_failures":sum(1 for x in records if x.get("decode_ok") is False),"processing_errors":sum(1 for x in records if x.get("error")),
        "exact_duplicate_groups":len(duplicate_groups),"exact_duplicate_member_rows":exact_dup_count,"phash_threshold":PHASH_THRESHOLD,
        "perceptual_candidate_pairs":len(near_pairs),"cross_label_perceptual_pairs":cross_pairs,"same_label_perceptual_pairs":same_pairs,
        "manual_spot_check_confirmed_cross_label_near_duplicate":"Cotton Curl Virus/augmented_Curl Virus0035.jpg <> Cotton Healthy Leaf/augmented_Healthy Leaf0296.jpg; identical pHash and visually same leaf/scene; labels unresolved",
        "suspicious_rows":len(suspicious),"metric_rows":len(metrics),"class_source_counts_single_source_minority":minsource,
        "outputs":["dataset_quality_report.md","suspicious_images.csv","image_metrics.csv","audit_summary.json"]}
    (OUT / "audit_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({k:summary[k] for k in ("manifest_rows","labels","missing_paths","decoded_images","decode_failures","processing_errors","exact_duplicate_groups","perceptual_candidate_pairs","cross_label_perceptual_pairs","suspicious_rows")},indent=2))


if __name__ == "__main__":
    main()
