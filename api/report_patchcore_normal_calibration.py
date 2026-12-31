#!/usr/bin/env python3
"""Build per-anomaly review files from normal-only calibration JSON.

Reads saved validation JSON only. No model loading, inference, threshold selection,
or held-out test access occurs in this utility.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def _values(rows: list[dict[str, Any]], key: str) -> list[float]:
    result = []
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            result.append(number)
    return result


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return statistics.mean(values), statistics.pstdev(values)


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{number:.{digits}f}" if math.isfinite(number) else "n/a"


def flatten_anomaly_cases(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Aggregate repeated anomaly evaluations by path, target FPR, and filename."""
    fold_results = report.get("fold_results")
    if not isinstance(fold_results, list) or not fold_results:
        raise ValueError("Calibration JSON is missing non-empty fold_results")

    grouped: dict[tuple[str, float, str], list[dict[str, Any]]] = defaultdict(list)
    for fold in fold_results:
        path = fold.get("path")
        target = fold.get("target_normal_pixel_fpr")
        cases = fold.get("anomaly_per_image")
        if not path or target is None or not isinstance(cases, list):
            raise ValueError("Each fold must include path, target_normal_pixel_fpr, and anomaly_per_image")
        for case in cases:
            filename = case.get("filename")
            if not filename:
                raise ValueError("An anomaly case is missing filename")
            grouped[(str(path), float(target), str(filename))].append({
                **case,
                "threshold_from_normal_only": fold.get("threshold_from_normal_only"),
            })

    output: list[dict[str, Any]] = []
    fields = (
        "gt_pixels", "gt_retained_by_mask", "gt_mask_coverage",
        "tp", "fp", "fn", "pixel_recall", "pixel_f1",
        "threshold_from_normal_only",
    )
    for (path, target, filename), rows in sorted(grouped.items()):
        result: dict[str, Any] = {
            "path": path,
            "target_normal_pixel_fpr": target,
            "filename": filename,
            "folds_evaluated": len(rows),
        }
        for field in fields:
            mean, std = _mean_std(_values(rows, field))
            result[field + "_mean"] = mean
            result[field + "_std"] = std
        for metric in ("pixel_recall", "pixel_f1"):
            values = _values(rows, metric)
            result[metric + "_min"] = min(values) if values else None
            result[metric + "_max"] = max(values) if values else None
        output.append(result)
    return output


def markdown_report(report: dict[str, Any], cases: list[dict[str, Any]]) -> str:
    lines = [
        "# ForgeGuard PCB2 normal-only calibration case review",
        "",
        "Validation-only analysis of saved calibration JSON; no inference was run.",
        "",
        "## Operating-point summary",
        "",
        "| Path | Target normal FPR | Held-out normal FPR | Normal image alarm | Anomaly P / R / F1 | Combined P / R / F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in report.get("summary", []):
        lines.append(
            "| {} | {} | {} | {} | {} / {} / {} | {} / {} / {} |".format(
                row.get("path", "n/a"),
                _fmt(float(row.get("target_normal_pixel_fpr", 0.0)) * 100.0, 3) + "%",
                _fmt(row.get("held_out_normal_pixel_fpr_within_mask_mean"), 4),
                _fmt(row.get("held_out_normal_image_false_alarm_rate_mean"), 3),
                _fmt(row.get("anomaly_pixel_precision_mean"), 4),
                _fmt(row.get("anomaly_pixel_recall_micro_mean"), 4),
                _fmt(row.get("anomaly_pixel_f1_micro_mean"), 4),
                _fmt(row.get("combined_pixel_precision_mean"), 4),
                _fmt(row.get("combined_pixel_recall_mean"), 4),
                _fmt(row.get("combined_pixel_f1_mean"), 4),
            )
        )

    operating_points = sorted({
        (row["path"], float(row["target_normal_pixel_fpr"])) for row in cases
    })
    for path, target in operating_points:
        subset = [
            row for row in cases
            if row["path"] == path and float(row["target_normal_pixel_fpr"]) == target
        ]
        subset.sort(key=lambda row: (
            row["pixel_recall_mean"] if row["pixel_recall_mean"] is not None else -1.0,
            row["pixel_f1_mean"] if row["pixel_f1_mean"] is not None else -1.0,
        ))
        lines.extend([
            "",
            "## {} — target normal FPR {}%".format(path, _fmt(target * 100, 3)),
            "",
            "| Image | Mean recall | Recall min–max | Mean F1 | GT mask coverage |",
            "|---|---:|---:|---:|---:|",
        ])
        for row in subset[:5]:
            lines.append(
                "| {} | {} | {}–{} | {} | {} |".format(
                    row["filename"],
                    _fmt(row["pixel_recall_mean"], 3),
                    _fmt(row["pixel_recall_min"], 3),
                    _fmt(row["pixel_recall_max"], 3),
                    _fmt(row["pixel_f1_mean"], 4),
                    _fmt(row["gt_mask_coverage_mean"], 3),
                )
            )

    lines.extend([
        "",
        "## Metric definitions and safeguards",
        "",
        "- Anomaly P/R/F1 use the nine anomalous validation images only. They exclude held-out normal-image false positives.",
        "- Combined P/R/F1 include false-positive pixels on held-out normal images and non-defect pixels on anomalous images.",
        "- Held-out normal pixel FPR is measured within the selected mask path; normal image alarm is the share of held-out normal images with at least one predicted anomaly pixel.",
        "- Thresholds are estimated only from calibration-fold normal images. Defect annotations are not used for threshold selection.",
        "- The same anomalous validation images recur in each fold. Fold repetitions are not independent anomaly test sets.",
        "- These are validation diagnostics, not production guarantees. Keep the held-out test split untouched until the model and thresholding policy are frozen.",
        "",
        "The CSV includes fold-averaged per-image recall/F1, their standard deviations and ranges, TP/FP/FN, GT-mask coverage, and the fold-specific calibrated thresholds.",
        "",
    ])
    return "\n".join(lines)


def write_report(input_path: Path, output_dir: Path) -> tuple[Path, Path]:
    report = json.loads(input_path.read_text(encoding="utf-8"))
    cases = flatten_anomaly_cases(report)
    if not cases:
        raise ValueError("No per-anomaly fold results were found")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "anomaly_case_summary.csv"
    md_path = output_dir / "case_review.md"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cases[0].keys()))
        writer.writeheader()
        writer.writerows(cases)
    md_path.write_text(markdown_report(report, cases), encoding="utf-8")
    return csv_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize per-anomaly PatchCore normal-only calibration results."
    )
    parser.add_argument(
        "--input",
        default=(
            "runs/forgeguard-patchcore/pcb2/diagnostics-normal-only-calibration/"
            "normal_only_threshold_calibration/summary.json"
        ),
    )
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError("Calibration summary JSON not found: {}".format(input_path))
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir else input_path.parent / "case_review"
    )
    csv_path, md_path = write_report(input_path, output_dir)
    print("PCB2 normal-only calibration case review")
    print("Per-anomaly CSV:", csv_path)
    print("Markdown review:", md_path)
    print("Held-out test split: NOT USED; no model loaded and no inference run.")


if __name__ == "__main__":
    main()
