"""Create a correctly scoped report from the external image metric audit."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "ML" / "dataset" / "processed" / "pretrain_v2"
QUALITY = OUT / "external_image_quality"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def percentile(values, pct):
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * pct / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return round(values[lo] if lo == hi else values[lo] * (hi - pos) + values[hi] * (pos - lo), 3)


def main():
    metrics = read_csv(QUALITY / "image_metrics.csv")
    suspicious = read_csv(QUALITY / "suspicious_images.csv")
    reasons = Counter(r["reason"] for r in suspicious)
    by_source = defaultdict(list)
    for row in metrics:
        by_source[row["source"]].append(row)
    source_stats = {}
    for source, rows in sorted(by_source.items()):
        widths = [int(r["width"]) for r in rows]
        heights = [int(r["height"]) for r in rows]
        ratios = [float(r["aspect_ratio"]) for r in rows]
        brightness = [float(r["brightness_mean"]) for r in rows]
        edge = [float(r["edge_variance"]) for r in rows]
        source_stats[source] = {
            "images_with_metrics": len(rows),
            "median_width": percentile(widths, 50), "median_height": percentile(heights, 50),
            "aspect_ratio_p05": percentile(ratios, 5), "aspect_ratio_median": percentile(ratios, 50),
            "aspect_ratio_p95": percentile(ratios, 95),
            "brightness_median_0_255": percentile(brightness, 50),
            "edge_variance_median_screening_only": percentile(edge, 50),
            "metric_flag_counts": dict(Counter(r["reason"] for r in suspicious if r["source"] == source)),
        }
    summary = {
        "scope": "acquired external candidate image files only",
        "manifest_rows": 12503,
        "images_with_metrics": len(metrics),
        "images_with_any_metric_or_integrity_flag": len(set(r["image_path"] for r in suspicious)),
        "suspicious_reason_rows": len(suspicious),
        "reason_counts": dict(reasons),
        "per_source": source_stats,
        "interpretation": "Metrics are image-quality screening leads only. They cannot confirm crop, disease, disease stage, specimen independence or label correctness. Similarity triage is documented separately.",
    }
    (QUALITY / "external_image_quality_summary_v2.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# External candidate image-quality summary",
        "",
        "Scope: the acquired image files listed in `external_audit_manifest_v2.csv` only. This report describes technical image properties, not disease-label accuracy.",
        "",
        f"- Manifest records: {summary['manifest_rows']:,}.",
        f"- Files with computed metrics: {len(metrics):,}.",
        f"- Paths represented in integrity/quality screening flags: {summary['images_with_any_metric_or_integrity_flag']:,} ({len(suspicious):,} reason rows).",
        f"- Reason counts: `{dict(reasons)}`.",
        "- Perceptual pair enumeration was skipped here because a separate, stronger feature-based duplicate audit is recorded in `external_strong_duplicate_summary_v2.json`.",
        "- No threshold flag is treated as proof of disease-label error. Review original pixels and source metadata where image usability is in question.",
        "",
        "| Candidate dataset | Metrics | Median W×H | Aspect P05 / median / P95 | Median brightness (0–255) | Median edge-variance screen | Review reason rows |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for source, stats in source_stats.items():
        lines.append(
            f"| {source} | {stats['images_with_metrics']:,} | {stats['median_width']}×{stats['median_height']} | "
            f"{stats['aspect_ratio_p05']} / {stats['aspect_ratio_median']} / {stats['aspect_ratio_p95']} | "
            f"{stats['brightness_median_0_255']} | {stats['edge_variance_median_screening_only']} | {stats['metric_flag_counts']} |"
        )
    lines += [
        "",
        "Full per-file values are in `image_metrics.csv`; paths, reasons and suggested review actions are in `suspicious_images.csv`. Duplicate review reasons are emitted per image pair, so a single image can appear in multiple rows and counts can exceed affected image paths. Source-level statistics are descriptive and may reflect acquisition style; they are not quality rankings. The blur and border values are screening metrics only, not diagnostic evidence.",
        "",
    ]
    (QUALITY / "external_image_quality_report_v2.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"images_with_metrics": len(metrics), "flagged_paths": summary["images_with_any_metric_or_integrity_flag"], "reason_counts": dict(reasons)}, indent=2))


if __name__ == "__main__":
    main()
