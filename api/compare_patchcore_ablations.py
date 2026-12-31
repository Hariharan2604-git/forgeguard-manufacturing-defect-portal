#!/usr/bin/env python3
"""Compare baseline, layer2-only and layer3-only PatchCore validation reports.

Reads saved normal-only calibration JSON only. Does not run inference, select
thresholds, load models, or access the held-out test split.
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

EXPERIMENTS = ("baseline", "layer2_only", "layer3_only")
METRICS = (
    "combined_pixel_precision",
    "combined_pixel_recall",
    "combined_pixel_f1",
    "held_out_normal_pixel_fpr_within_mask",
    "held_out_normal_image_false_alarm_rate",
    "anomaly_pixel_precision",
    "anomaly_pixel_recall_micro",
    "anomaly_pixel_f1_micro",
    "anomaly_pixel_recall_min",
    "anomaly_gt_mask_coverage",
)


def number(value: Any, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Expected numeric {}: {!r}".format(field, value)) from exc
    if not math.isfinite(result):
        raise ValueError("Expected finite {}: {!r}".format(field, value))
    return result


def fmt(value: Any, digits: int = 4, percent: bool = False) -> str:
    if value is None:
        return "n/a"
    value = float(value)
    if not math.isfinite(value):
        return "n/a"
    return ("{:.{}f}%".format(value * 100, digits) if percent
            else "{:.{}f}".format(value, digits))


def load_report(path: str | Path, name: str) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError("{} report not found: {}".format(name, source))
    try:
        report = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("{} report is invalid JSON: {}".format(name, exc)) from exc
    if not isinstance(report, dict):
        raise ValueError("{} report must be a JSON object".format(name))
    if report.get("split") != "val" or report.get("category") != "pcb2":
        raise ValueError("{} must be a PCB2 validation report; test reports are rejected".format(name))
    if not report.get("summary") or not report.get("fold_results"):
        raise ValueError("{} report is missing summary or fold_results".format(name))
    report["_source_path"] = str(source)
    return report


def validate_compatible(reports: dict[str, dict[str, Any]]) -> None:
    base = reports["baseline"]
    fields = (
        "category", "split", "normal_images", "anomaly_images",
        "folds", "seed", "max_calibration_samples_per_image",
    )
    for name, report in reports.items():
        for field in fields:
            if report.get(field) != base.get(field):
                raise ValueError(
                    "Incompatible reports: {} {}={!r}; baseline={!r}".format(
                        name, field, report.get(field), base.get(field)
                    )
                )
        targets = [number(x, "target_normal_pixel_fprs")
                   for x in report.get("target_normal_pixel_fprs", [])]
        base_targets = [number(x, "target_normal_pixel_fprs")
                        for x in base.get("target_normal_pixel_fprs", [])]
        if targets != base_targets or report.get("paths") != base.get("paths"):
            raise ValueError("{} has a different target FPR grid or mask paths".format(name))
    if base.get("normal_images") != 90 or base.get("anomaly_images") != 9:
        raise ValueError(
            "Expected the established PCB2 validation cohort (90 normal, 9 anomalous); "
            "got {} normal and {} anomalous".format(
                base.get("normal_images"), base.get("anomaly_images")
            )
        )


def summary_index(report: dict[str, Any]) -> dict[tuple[str, float], dict[str, Any]]:
    result = {}
    for row in report["summary"]:
        key = (str(row.get("path")), number(row.get("target_normal_pixel_fpr"), "target FPR"))
        if key in result:
            raise ValueError("Duplicate summary operating point: {}".format(key))
        for metric in METRICS:
            if row.get(metric + "_mean") is None:
                raise ValueError("Missing {}_mean at {}".format(metric, key))
        result[key] = row
    return result


def per_image_index(report: dict[str, Any]) -> dict[tuple[str, float, str], dict[str, Any]]:
    grouped: dict[tuple[str, float, str], list[dict[str, Any]]] = defaultdict(list)
    for fold in report["fold_results"]:
        path = str(fold.get("path"))
        target = number(fold.get("target_normal_pixel_fpr"), "fold target FPR")
        cases = fold.get("anomaly_per_image")
        if not isinstance(cases, list):
            raise ValueError("Fold result missing anomaly_per_image")
        for case in cases:
            filename = case.get("filename")
            if not filename:
                raise ValueError("Anomaly case missing filename")
            grouped[(path, target, str(filename))].append(case)

    result = {}
    expected_folds = int(report["folds"])
    for key, rows in grouped.items():
        if len(rows) != expected_folds:
            raise ValueError(
                "Anomaly case {} is missing from one or more folds: {} of {}".format(
                    key, len(rows), expected_folds
                )
            )
        recalls = [number(row.get("pixel_recall"), "pixel_recall") for row in rows]
        f1s = [number(row.get("pixel_f1"), "pixel_f1") for row in rows]
        coverage = [
            number(row["gt_mask_coverage"], "gt_mask_coverage")
            for row in rows if row.get("gt_mask_coverage") is not None
        ]
        result[key] = {
            "folds_evaluated": len(rows),
            "pixel_recall_mean": statistics.mean(recalls),
            "pixel_recall_std": statistics.pstdev(recalls),
            "pixel_recall_min": min(recalls),
            "pixel_recall_max": max(recalls),
            "pixel_f1_mean": statistics.mean(f1s),
            "pixel_f1_std": statistics.pstdev(f1s),
            "gt_mask_coverage_mean": statistics.mean(coverage) if coverage else None,
        }
    return result


def build_comparison(reports: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    validate_compatible(reports)
    sums = {name: summary_index(report) for name, report in reports.items()}
    cases = {name: per_image_index(report) for name, report in reports.items()}
    keys = set(sums["baseline"])
    for name in EXPERIMENTS[1:]:
        if set(sums[name]) != keys:
            raise ValueError("{} has different path/target operating points".format(name))

    rows = []
    for path, target in sorted(keys):
        for name in EXPERIMENTS:
            summary = sums[name][(path, target)]
            by_image = {
                filename: metric
                for (case_path, case_target, filename), metric in cases[name].items()
                if case_path == path and math.isclose(case_target, target, rel_tol=0, abs_tol=1e-12)
            }
            if len(by_image) != int(reports[name]["anomaly_images"]):
                raise ValueError(
                    "{} {} target {} has {} anomaly cases; expected {}".format(
                        name, path, target, len(by_image), reports[name]["anomaly_images"]
                    )
                )
            worst_name, worst = min(
                by_image.items(),
                key=lambda item: (item[1]["pixel_recall_mean"], item[1]["pixel_f1_mean"], item[0])
            )
            row = {
                "experiment": name,
                "path": path,
                "target_normal_pixel_fpr": target,
                "folds": summary["folds"],
                "held_out_normal_pixel_fpr_mean": summary["held_out_normal_pixel_fpr_within_mask_mean"],
                "held_out_normal_pixel_fpr_std": summary["held_out_normal_pixel_fpr_within_mask_std"],
                "normal_image_alarm_rate_mean": summary["held_out_normal_image_false_alarm_rate_mean"],
                "normal_image_alarm_rate_std": summary["held_out_normal_image_false_alarm_rate_std"],
                "anomaly_precision_mean": summary["anomaly_pixel_precision_mean"],
                "anomaly_recall_mean": summary["anomaly_pixel_recall_micro_mean"],
                "anomaly_f1_mean": summary["anomaly_pixel_f1_micro_mean"],
                "combined_precision_mean": summary["combined_pixel_precision_mean"],
                "combined_precision_std": summary["combined_pixel_precision_std"],
                "combined_recall_mean": summary["combined_pixel_recall_mean"],
                "combined_recall_std": summary["combined_pixel_recall_std"],
                "combined_f1_mean": summary["combined_pixel_f1_mean"],
                "combined_f1_std": summary["combined_pixel_f1_std"],
                "anomaly_min_recall_fold_mean": summary["anomaly_pixel_recall_min_mean"],
                "mean_gt_mask_coverage": summary["anomaly_gt_mask_coverage_mean"],
                "worst_anomaly_filename": worst_name,
                "worst_anomaly_recall_mean": worst["pixel_recall_mean"],
                "worst_anomaly_recall_min_fold": worst["pixel_recall_min"],
                "worst_anomaly_f1_mean": worst["pixel_f1_mean"],
                "zero_mean_recall_anomaly_images": sum(
                    metric["pixel_recall_mean"] == 0.0 for metric in by_image.values()
                ),
                "source_json": reports[name].get("_source_path", "<in-memory-test-report>"),
            }
            rows.append(row)

    groups: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["path"], row["target_normal_pixel_fpr"])].append(row)
    for group in groups.values():
        ordered = sorted(
            group,
            key=lambda row: (
                -row["combined_f1_mean"],
                row["normal_image_alarm_rate_mean"],
                row["held_out_normal_pixel_fpr_mean"],
                -row["worst_anomaly_recall_mean"],
            ),
        )
        for rank, row in enumerate(ordered, 1):
            row["combined_f1_rank"] = rank

    image_rows = []
    for name in EXPERIMENTS:
        for (path, target, filename), metric in sorted(cases[name].items()):
            image_rows.append({
                "experiment": name,
                "path": path,
                "target_normal_pixel_fpr": target,
                "filename": filename,
                **metric,
            })
    return rows, image_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("No rows to write: {}".format(path))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def markdown_report(
    reports: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
    image_rows: list[dict[str, Any]],
) -> str:
    lines = [
        "# ForgeGuard PCB2 PatchCore feature-layer ablation comparison",
        "",
        "Validation-only comparison; no model inference, threshold selection or held-out test evaluation was performed.",
        "",
        "## Protocol checks",
        "",
        "| Item | Value |",
        "|---|---:|",
        "| Cohort | PCB2 validation |",
        "| Normal / anomalous images | {} / {} |".format(
            reports["baseline"]["normal_images"], reports["baseline"]["anomaly_images"]
        ),
        "| Folds / seed | {} / {} |".format(reports["baseline"]["folds"], reports["baseline"]["seed"]),
        "| Target FPRs | {} |".format(", ".join(
            fmt(value, 3, True) for value in reports["baseline"]["target_normal_pixel_fprs"]
        )),
        "| Paths | {} |".format(", ".join(reports["baseline"]["paths"])),
        "",
        "Declared cohort, fold, seed, target-grid and path metadata match across all three reports. This does not prove local dataset bytes or preprocessing were identical.",
        "",
        "## Matched operating-point leaders",
        "",
        "| Path | Target FPR | Best model | Combined F1 | Normal alarm | Normal pixel FPR | Worst anomaly recall |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["path"], row["target_normal_pixel_fpr"])].append(row)
    for (path, target), group in sorted(grouped.items()):
        winner = min(group, key=lambda row: row["combined_f1_rank"])
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} ({}) |".format(
                path, fmt(target, 3, True), winner["experiment"],
                fmt(winner["combined_f1_mean"]),
                fmt(winner["normal_image_alarm_rate_mean"], 3, True),
                fmt(winner["held_out_normal_pixel_fpr_mean"], 3, True),
                fmt(winner["worst_anomaly_recall_mean"], 3, True),
                winner["worst_anomaly_filename"],
            )
        )

    lines.extend([
        "",
        "## Full comparison",
        "",
        "| Model | Path | Target FPR | Combined P | Combined R | Combined F1 | F1 SD | Normal alarm | Normal FPR | Worst-image recall | Zero-recall images |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in sorted(rows, key=lambda x: (x["path"], x["target_normal_pixel_fpr"], x["combined_f1_rank"])):
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                row["experiment"], row["path"], fmt(row["target_normal_pixel_fpr"], 3, True),
                fmt(row["combined_precision_mean"]), fmt(row["combined_recall_mean"]),
                fmt(row["combined_f1_mean"]), fmt(row["combined_f1_std"]),
                fmt(row["normal_image_alarm_rate_mean"], 2, True),
                fmt(row["held_out_normal_pixel_fpr_mean"], 2, True),
                fmt(row["worst_anomaly_recall_mean"], 2, True),
                row["zero_mean_recall_anomaly_images"],
            )
        )

    lines.extend([
        "",
        "## Worst anomaly per model/path/target",
        "",
        "| Model | Path | Target FPR | Image | Mean recall | Recall range | Mean F1 | Mask coverage |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ])
    image_groups: dict[tuple[str, str, float], list[dict[str, Any]]] = defaultdict(list)
    for item in image_rows:
        image_groups[(item["experiment"], item["path"], item["target_normal_pixel_fpr"])].append(item)
    for (name, path, target), group in sorted(image_groups.items()):
        worst = min(group, key=lambda x: (x["pixel_recall_mean"], x["pixel_f1_mean"], x["filename"]))
        lines.append(
            "| {} | {} | {} | {} | {} | {}–{} | {} | {} |".format(
                name, path, fmt(target, 3, True), worst["filename"],
                fmt(worst["pixel_recall_mean"], 3, True),
                fmt(worst["pixel_recall_min"], 3, True),
                fmt(worst["pixel_recall_max"], 3, True),
                fmt(worst["pixel_f1_mean"]),
                fmt(worst["gt_mask_coverage_mean"], 3, True),
            )
        )

    lines.extend([
        "",
        "## Interpretation safeguards",
        "",
        "- Rank 1 is the highest mean combined validation pixel F1 at the same path and target FPR. It is not a deployment recommendation.",
        "- Tie-breakers: lower normal-image alarm, lower held-out normal pixel FPR, then higher worst-anomaly recall.",
        "- Combined precision/recall/F1 include false positives on held-out normal images; anomaly-only metrics do not.",
        "- The same anomalous validation images recur in every fold. Fold repetitions are not independent anomaly test samples.",
        "- Only declared metadata is compared. Confirm data split, image preprocessing, augmentation, coreset selection and checkpoint policy are otherwise identical before attributing differences to feature layers.",
        "- Do not select a production model or threshold, or access the official held-out test split, from this validation report alone.",
        "",
        "## Input reports",
        "",
    ])
    for name in EXPERIMENTS:
        lines.append("- {}: {}".format(name, reports[name]["_source_path"]))
    return "\n".join(lines) + "\n"


def compare_files(
    baseline: str | Path,
    layer2: str | Path,
    layer3: str | Path,
    output_dir: str | Path,
) -> tuple[Path, Path, Path]:
    reports = {
        "baseline": load_report(baseline, "baseline"),
        "layer2_only": load_report(layer2, "layer2_only"),
        "layer3_only": load_report(layer3, "layer3_only"),
    }
    rows, image_rows = build_comparison(reports)
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    summary_csv = out / "ablation_comparison.csv"
    per_image_csv = out / "per_image_comparison.csv"
    md = out / "ablation_comparison.md"
    write_csv(summary_csv, rows)
    write_csv(per_image_csv, image_rows)
    md.write_text(markdown_report(reports, rows, image_rows), encoding="utf-8")
    return summary_csv, per_image_csv, md


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare baseline, layer2-only and layer3-only PCB2 validation calibration."
    )
    parser.add_argument(
        "--baseline",
        default="runs/forgeguard-patchcore/pcb2/diagnostics-normal-only-calibration/normal_only_threshold_calibration/summary.json",
    )
    parser.add_argument(
        "--layer2",
        default="runs/forgeguard-patchcore-ablation/diagnostics-layer2-only/normal_only_threshold_calibration/summary.json",
    )
    parser.add_argument(
        "--layer3",
        default="runs/forgeguard-patchcore-ablation/diagnostics-layer3-only/normal_only_threshold_calibration/summary.json",
    )
    parser.add_argument("--output-dir", default="runs/forgeguard-patchcore-ablation/comparison")
    args = parser.parse_args()
    paths = compare_files(args.baseline, args.layer2, args.layer3, args.output_dir)
    print("ForgeGuard PCB2 feature-layer ablation comparison complete")
    print("Matched operating-point CSV:", paths[0])
    print("Per-image comparison CSV:", paths[1])
    print("Markdown comparison:", paths[2])
    print("Validation-only. Held-out test split was not read.")


if __name__ == "__main__":
    main()
