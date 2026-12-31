#!/usr/bin/env python3
"""Summarize existing PatchCore PCB2 validation score-separation diagnostics.

Reads only score_separation_by_image.csv and per_image.csv created by
diagnose_patchcore_validation.py. It performs no model inference, training,
threshold selection, or access to the held-out test split.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError("Required diagnostic CSV not found: {}".format(path))
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def number(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "")
    if value is None or str(value).strip() == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def percentile(values: Iterable[float], q: float) -> float | None:
    ordered = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not ordered:
        return None
    if not 0.0 <= q <= 100.0:
        raise ValueError("percentile q must be in [0, 100]")
    position = (len(ordered) - 1) * q / 100.0
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def describe(values: Iterable[float]) -> dict[str, Any]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return {"count": 0, "min": None, "p50": None, "p90": None, "p95": None, "p99": None, "max": None}
    return {
        "count": len(clean),
        "min": min(clean),
        "p50": percentile(clean, 50),
        "p90": percentile(clean, 90),
        "p95": percentile(clean, 95),
        "p99": percentile(clean, 99),
        "max": max(clean),
    }


def image_score_auc(normal_scores: list[float], anomaly_scores: list[float]) -> float | None:
    """Exact pairwise AUROC for small image-level lists; ties receive 0.5."""
    if not normal_scores or not anomaly_scores:
        return None
    wins = 0.0
    pairs = len(normal_scores) * len(anomaly_scores)
    for anomaly in anomaly_scores:
        for normal in normal_scores:
            if anomaly > normal:
                wins += 1.0
            elif anomaly == normal:
                wins += 0.5
    return wins / pairs


def merge_per_image(
    score_rows: list[dict[str, str]],
    prediction_rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    by_name = {row.get("filename", ""): row for row in prediction_rows}
    merged = []
    for row in score_rows:
        other = by_name.get(row.get("filename", ""), {})
        merged.append({**row, **other})
    return merged


def build_report(
    score_rows: list[dict[str, str]],
    prediction_rows: list[dict[str, str]],
    *,
    expected_images: int,
    expected_normal: int,
    expected_anomaly: int,
) -> dict[str, Any]:
    if not score_rows:
        raise ValueError("Score separation CSV contains no rows")

    rows = merge_per_image(score_rows, prediction_rows)
    normals = [row for row in rows if row.get("label") == "normal"]
    anomalies = [row for row in rows if row.get("label") == "anomaly"]
    if len(rows) != expected_images or len(normals) != expected_normal or len(anomalies) != expected_anomaly:
        raise ValueError(
            "Expected {} validation images ({} normal, {} anomaly), found {} ({} normal, {} anomaly). "
            "Check the diagnostic output directory before interpreting results.".format(
                expected_images, expected_normal, expected_anomaly,
                len(rows), len(normals), len(anomalies)
            )
        )

    normal_image_scores = [
        value for row in normals if (value := number(row, "image_score")) is not None
    ]
    anomaly_image_scores = [
        value for row in anomalies if (value := number(row, "image_score")) is not None
    ]
    normal_roi_p95 = [
        value for row in normals if (value := number(row, "non_gt_roi_score_p95")) is not None
    ]
    normal_roi_p99 = [
        value for row in normals if (value := number(row, "non_gt_roi_score_p99")) is not None
    ]
    anomaly_gt_median = [
        value for row in anomalies if (value := number(row, "gt_score_median")) is not None
    ]
    anomaly_gt_p90 = [
        value for row in anomalies if (value := number(row, "gt_score_p90")) is not None
    ]
    anomaly_gt_p95 = [
        value for row in anomalies if (value := number(row, "gt_score_p95")) is not None
    ]
    anomaly_gt_p99 = [
        value for row in anomalies if (value := number(row, "gt_score_p99")) is not None
    ]
    gt_above_non_gt_p95 = [
        value for row in anomalies if (value := number(row, "gt_fraction_above_non_gt_p95")) is not None
    ]
    gt_above_non_gt_p99 = [
        value for row in anomalies if (value := number(row, "gt_fraction_above_non_gt_p99")) is not None
    ]

    anomaly_detail = []
    for row in anomalies:
        gt_pixels = number(row, "gt_pixels") or 0.0
        roi_fn = number(row, "default_roi_fn")
        roi_tp = number(row, "default_roi_tp")
        roi_fp = number(row, "default_roi_fp")
        foreground_fn = number(row, "default_foreground_fn")
        foreground_tp = number(row, "default_foreground_tp")
        foreground_fp = number(row, "default_foreground_fp")
        anomaly_detail.append({
            "filename": row.get("filename"),
            "gt_pixels": int(gt_pixels),
            "image_score": number(row, "image_score"),
            "gt_score_median": number(row, "gt_score_median"),
            "gt_score_p90": number(row, "gt_score_p90"),
            "gt_score_p95": number(row, "gt_score_p95"),
            "gt_score_p99": number(row, "gt_score_p99"),
            "gt_score_max": number(row, "gt_score_max"),
            "non_gt_roi_score_p95": number(row, "non_gt_roi_score_p95"),
            "non_gt_roi_score_p99": number(row, "non_gt_roi_score_p99"),
            "gt_fraction_above_non_gt_p95": number(row, "gt_fraction_above_non_gt_p95"),
            "gt_fraction_above_non_gt_p99": number(row, "gt_fraction_above_non_gt_p99"),
            "roi_prediction_tp": int(roi_tp) if roi_tp is not None else None,
            "roi_prediction_fp": int(roi_fp) if roi_fp is not None else None,
            "roi_prediction_fn": int(roi_fn) if roi_fn is not None else None,
            "roi_prediction_recall": (
                float(roi_tp / (roi_tp + roi_fn))
                if roi_tp is not None and roi_fn is not None and roi_tp + roi_fn else None
            ),
            "foreground_prediction_tp": int(foreground_tp) if foreground_tp is not None else None,
            "foreground_prediction_fp": int(foreground_fp) if foreground_fp is not None else None,
            "foreground_prediction_fn": int(foreground_fn) if foreground_fn is not None else None,
            "foreground_prediction_recall": (
                float(foreground_tp / (foreground_tp + foreground_fn))
                if foreground_tp is not None and foreground_fn is not None and foreground_tp + foreground_fn else None
            ),
        })

    normal_detail = []
    for row in normals:
        normal_detail.append({
            "filename": row.get("filename"),
            "image_score": number(row, "image_score"),
            "non_gt_roi_score_p95": number(row, "non_gt_roi_score_p95"),
            "non_gt_roi_score_p99": number(row, "non_gt_roi_score_p99"),
            "roi_prediction_fp": number(row, "default_roi_fp"),
            "foreground_prediction_fp": number(row, "default_foreground_fp"),
        })

    anomaly_by_weakest_separation = sorted(
        anomaly_detail,
        key=lambda row: (
            row["gt_fraction_above_non_gt_p95"]
            if row["gt_fraction_above_non_gt_p95"] is not None else -1.0
        ),
    )
    normal_by_image_score = sorted(
        normal_detail,
        key=lambda row: row["image_score"] if row["image_score"] is not None else -1.0,
        reverse=True,
    )
    normal_by_roi_fp = sorted(
        normal_detail,
        key=lambda row: row["roi_prediction_fp"] if row["roi_prediction_fp"] is not None else -1.0,
        reverse=True,
    )

    return {
        "category": "pcb2",
        "split": "val",
        "images": len(rows),
        "normal_images": len(normals),
        "anomaly_images": len(anomalies),
        "image_score_separation": {
            "normal_image_score_distribution": describe(normal_image_scores),
            "anomaly_image_score_distribution": describe(anomaly_image_scores),
            "max_pixel_anomaly_score_auc": image_score_auc(
                normal_image_scores, anomaly_image_scores
            ),
        },
        "normal_roi_score_tail_across_images": {
            "per_image_roi_p95_distribution": describe(normal_roi_p95),
            "per_image_roi_p99_distribution": describe(normal_roi_p99),
        },
        "anomaly_ground_truth_score_distribution_across_images": {
            "per_image_gt_median_distribution": describe(anomaly_gt_median),
            "per_image_gt_p90_distribution": describe(anomaly_gt_p90),
            "per_image_gt_p95_distribution": describe(anomaly_gt_p95),
            "per_image_gt_p99_distribution": describe(anomaly_gt_p99),
        },
        "within_anomaly_image_defect_vs_non_defect_separation": {
            "gt_fraction_above_same_image_non_gt_roi_p95": describe(gt_above_non_gt_p95),
            "gt_fraction_above_same_image_non_gt_roi_p99": describe(gt_above_non_gt_p99),
        },
        "anomalies_weakest_score_separation_first": anomaly_by_weakest_separation,
        "normal_images_highest_image_score_first": normal_by_image_score[:10],
        "normal_images_highest_roi_false_positive_count_first": normal_by_roi_fp[:10],
        "interpretation_notes": [
            "Diagnostic AUC compares each image's maximum pixel anomaly-map score; it is not Anomalib's image-level pred_score AUROC.",
            "Per-image score percentiles are summarized across images; they are not pooled pixel-level percentiles.",
            "Within-anomaly separation compares annotated defect pixels against non-defect pixels in the same image-derived ROI.",
            "All figures are validation diagnostics. They are not independent test performance and must not be used as deployment guarantees.",
        ],
    }


def markdown_report(report: dict[str, Any]) -> str:
    image = report["image_score_separation"]
    normal = image["normal_image_score_distribution"]
    anomaly = image["anomaly_image_score_distribution"]
    separation = report["within_anomaly_image_defect_vs_non_defect_separation"]
    p95 = separation["gt_fraction_above_same_image_non_gt_roi_p95"]
    p99 = separation["gt_fraction_above_same_image_non_gt_roi_p99"]

    lines = [
        "# ForgeGuard PCB2 PatchCore score-separation report",
        "",
        "Validation-only analysis of existing CSV diagnostics; no inference or training was run.",
        "",
        "## Maximum pixel-anomaly-score separation",
        "",
        "| Metric | Normal images | Anomaly images |",
        "|---|---:|---:|",
        "| Count | {} | {} |".format(normal["count"], anomaly["count"]),
        "| Median image score | {} | {} |".format(fmt(normal["p50"]), fmt(anomaly["p50"])),
        "| 90th percentile | {} | {} |".format(fmt(normal["p90"]), fmt(anomaly["p90"])),
        "| 95th percentile | {} | {} |".format(fmt(normal["p95"]), fmt(anomaly["p95"])),
        "| Maximum | {} | {} |".format(fmt(normal["max"]), fmt(anomaly["max"])),
        "",
        "Diagnostic AUC from saved maximum pixel anomaly-map scores: **{}**".format(
            fmt(image["max_pixel_anomaly_score_auc"])
        ),
        "",
        "## Defect-pixel score separation within anomalous ROIs",
        "",
        "Fraction of annotated defect pixels scoring above the same image's non-defect ROI score tail:",
        "",
        "- Above non-defect ROI p95: median {}, minimum {}.".format(
            fmt(p95["p50"]), fmt(p95["min"])
        ),
        "- Above non-defect ROI p99: median {}, minimum {}.".format(
            fmt(p99["p50"]), fmt(p99["min"])
        ),
        "",
        "## Anomalous images with weakest score separation",
        "",
        "| Image | GT pixels | GT p90 | Non-GT ROI p95 | GT fraction above non-GT p95 | ROI recall |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["anomalies_weakest_score_separation_first"]:
        lines.append(
            "| {} | {} | {} | {} | {} | {} |".format(
                row["filename"],
                row["gt_pixels"],
                fmt(row["gt_score_p90"]),
                fmt(row["non_gt_roi_score_p95"]),
                fmt(row["gt_fraction_above_non_gt_p95"]),
                fmt(row["roi_prediction_recall"]),
            )
        )
    lines.extend([
        "",
        "## Normal images with highest ROI false-positive counts",
        "",
        "| Image | Image score | ROI FP | Foreground FP |",
        "|---|---:|---:|---:|",
    ])
    for row in report["normal_images_highest_roi_false_positive_count_first"]:
        lines.append(
            "| {} | {} | {} | {} |".format(
                row["filename"], fmt(row["image_score"]),
                fmt(row["roi_prediction_fp"]), fmt(row["foreground_prediction_fp"])
            )
        )
    lines.extend([
        "",
        "## Caveats",
        "",
        "- All scores are validation-only and not independent test performance.",
        "- Per-image percentile summaries are not pooled pixel-level distributions.",
        "- Image-level AUROC is not pixel-level AUROC.",
        "- Do not select a production threshold or enable camera filtering from this report alone.",
        "",
    ])
    return "\n".join(lines)


def fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return "{:.5f}".format(value)
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze existing PCB2 PatchCore score-separation CSV files."
    )
    parser.add_argument(
        "--diagnostics-dir",
        default="runs/forgeguard-patchcore/pcb2/diagnostics-foreground-expansion-prediction",
    )
    parser.add_argument("--expected-images", type=int, default=99)
    parser.add_argument("--expected-normal", type=int, default=90)
    parser.add_argument("--expected-anomaly", type=int, default=9)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    diagnostics_dir = Path(args.diagnostics_dir).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else diagnostics_dir / "score_separation_report"
    )
    score_rows = read_csv(diagnostics_dir / "score_separation_by_image.csv")
    prediction_rows = read_csv(diagnostics_dir / "per_image.csv")
    report = build_report(
        score_rows,
        prediction_rows,
        expected_images=args.expected_images,
        expected_normal=args.expected_normal,
        expected_anomaly=args.expected_anomaly,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "score_separation_report.json"
    markdown_path = output_dir / "score_separation_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown_path.write_text(markdown_report(report), encoding="utf-8")

    print("PCB2 PatchCore score-separation report")
    print("Images: {} (normal={}, anomaly={})".format(
        report["images"], report["normal_images"], report["anomaly_images"]
    ))
    print("Maximum pixel anomaly-map score AUC:", fmt(report["image_score_separation"]["max_pixel_anomaly_score_auc"]))
    p95 = report["within_anomaly_image_defect_vs_non_defect_separation"]["gt_fraction_above_same_image_non_gt_roi_p95"]
    p99 = report["within_anomaly_image_defect_vs_non_defect_separation"]["gt_fraction_above_same_image_non_gt_roi_p99"]
    print("Median GT fraction above own non-GT ROI p95:", fmt(p95["p50"]))
    print("Minimum GT fraction above own non-GT ROI p95:", fmt(p95["min"]))
    print("\nAnomalies with weakest score separation:")
    for row in report["anomalies_weakest_score_separation_first"]:
        print(
            "{}: GT p90={} non-GT ROI p95={} GT>p95={} ROI recall={}".format(
                row["filename"], fmt(row["gt_score_p90"]),
                fmt(row["non_gt_roi_score_p95"]),
                fmt(row["gt_fraction_above_non_gt_p95"]),
                fmt(row["roi_prediction_recall"]),
            )
        )
    print("\nNormal images with most ROI false positives:")
    for row in report["normal_images_highest_roi_false_positive_count_first"][:5]:
        print("{}: image_score={} ROI_FP={}".format(
            row["filename"], fmt(row["image_score"]), fmt(row["roi_prediction_fp"])
        ))
    print("\nJSON report:", json_path)
    print("Markdown report:", markdown_path)
    print("Held-out test split: NOT USED; no model was loaded or trained.")


if __name__ == "__main__":
    main()
