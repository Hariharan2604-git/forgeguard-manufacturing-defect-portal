"""Normal-only cross-validated threshold calibration for PatchCore score maps.

Thresholds are estimated exclusively from normal validation images in each
calibration fold. They are then evaluated on disjoint normal images and on
anomalous validation images. This is a diagnostic, not an independent test.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


PATHS = ("full_frame", "rectangular_roi", "grabcut_foreground")


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    denominator = 2 * tp + fp + fn
    return float(2 * tp / denominator) if denominator else 0.0


def _path_mask(row: dict[str, Any], path: str) -> np.ndarray:
    scores = np.asarray(row["anomaly_map_native"])
    if path == "full_frame":
        return np.ones(scores.shape, dtype=bool)
    if path == "rectangular_roi":
        return np.asarray(row["roi_mask"], dtype=bool)
    if path == "grabcut_foreground":
        return np.asarray(row["foreground_mask"], dtype=bool)
    raise ValueError("Unknown calibration path: {}".format(path))


def sample_normal_scores(
    calibration_rows: list[dict[str, Any]],
    path: str,
    *,
    max_samples_per_image: int,
    seed: int,
) -> np.ndarray:
    """Sample only finite score pixels from normal calibration images."""
    if max_samples_per_image < 1:
        raise ValueError("max_samples_per_image must be >= 1")
    rng = np.random.default_rng(seed)
    chunks: list[np.ndarray] = []
    for row in sorted(calibration_rows, key=lambda item: item["filename"]):
        if row.get("label") != "normal":
            raise ValueError("Threshold calibration accepts normal images only")
        scores = np.asarray(row["anomaly_map_native"], dtype=np.float32)
        mask = _path_mask(row, path)
        values = scores[mask & np.isfinite(scores)]
        if values.size == 0:
            continue
        if values.size > max_samples_per_image:
            values = rng.choice(values, size=max_samples_per_image, replace=False)
        chunks.append(np.asarray(values, dtype=np.float32))
    if not chunks:
        raise ValueError("No finite normal scores available for path {}".format(path))
    return np.concatenate(chunks)


def split_normal_folds(
    normal_rows: list[dict[str, Any]],
    *,
    folds: int,
    seed: int,
) -> list[tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
    """Return (calibration normals, held-out normals) for deterministic folds."""
    if folds < 2:
        raise ValueError("folds must be >= 2")
    if folds > len(normal_rows):
        raise ValueError("folds cannot exceed the number of normal images")
    ordered = sorted(normal_rows, key=lambda item: item["filename"])
    permutation = np.random.default_rng(seed).permutation(len(ordered))
    held_out_indices = np.array_split(permutation, folds)
    result = []
    all_indices = set(range(len(ordered)))
    for indices in held_out_indices:
        held_set = {int(index) for index in indices.tolist()}
        calibration = [ordered[index] for index in sorted(all_indices - held_set)]
        held_out = [ordered[int(index)] for index in indices.tolist()]
        result.append((calibration, held_out))
    return result


def _evaluate_one_fold(
    records: list[dict[str, Any]],
    calibration_normals: list[dict[str, Any]],
    held_out_normals: list[dict[str, Any]],
    anomaly_rows: list[dict[str, Any]],
    *,
    path: str,
    target_fpr: float,
    max_samples_per_image: int,
    seed: int,
    fold_index: int,
) -> dict[str, Any]:
    calibration_scores = sample_normal_scores(
        calibration_normals,
        path,
        max_samples_per_image=max_samples_per_image,
        seed=seed + fold_index * 1009 + PATHS.index(path) * 9176,
    )
    threshold = float(np.quantile(calibration_scores, 1.0 - target_fpr))

    normal_fp = 0
    normal_eligible_pixels = 0
    normal_total_pixels = 0
    normal_images_with_fp = 0
    normal_fp_image_fractions: list[float] = []

    for row in held_out_normals:
        scores = np.asarray(row["anomaly_map_native"], dtype=np.float32)
        mask = _path_mask(row, path)
        prediction = (scores >= threshold) & mask & np.isfinite(scores)
        fp = int(prediction.sum())
        eligible = int(mask.sum())
        total_pixels = int(scores.size)
        normal_fp += fp
        normal_eligible_pixels += eligible
        normal_total_pixels += total_pixels
        normal_images_with_fp += int(fp > 0)
        normal_fp_image_fractions.append(fp / float(total_pixels) if total_pixels else 0.0)

    anomaly_tp = anomaly_fp = anomaly_fn = 0
    anomaly_gt_pixels = anomaly_gt_retained = 0
    anomaly_image_recalls: list[float] = []
    anomaly_image_f1s: list[float] = []
    anomaly_images_with_tp = 0
    anomaly_detail: list[dict[str, Any]] = []

    for row in anomaly_rows:
        scores = np.asarray(row["anomaly_map_native"], dtype=np.float32)
        mask = _path_mask(row, path)
        truth = np.asarray(row["truth"], dtype=bool)
        prediction = (scores >= threshold) & mask & np.isfinite(scores)
        tp = int(np.logical_and(prediction, truth).sum())
        fp = int(np.logical_and(prediction, ~truth).sum())
        fn = int(np.logical_and(~prediction, truth).sum())
        gt_pixels = int(truth.sum())
        retained = int(np.logical_and(truth, mask).sum())

        anomaly_tp += tp
        anomaly_fp += fp
        anomaly_fn += fn
        anomaly_gt_pixels += gt_pixels
        anomaly_gt_retained += retained
        recall = tp / float(tp + fn) if tp + fn else 0.0
        anomaly_image_recalls.append(recall)
        anomaly_image_f1s.append(f1_from_counts(tp, fp, fn))
        anomaly_images_with_tp += int(tp > 0)
        anomaly_detail.append({
            "filename": row["filename"],
            "gt_pixels": gt_pixels,
            "gt_retained_by_mask": retained,
            "gt_mask_coverage": retained / float(gt_pixels) if gt_pixels else None,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "pixel_recall": recall,
            "pixel_f1": f1_from_counts(tp, fp, fn),
        })

    total_fp = normal_fp + anomaly_fp
    total_tp = anomaly_tp
    total_fn = anomaly_fn
    combined_f1 = f1_from_counts(total_tp, total_fp, total_fn)
    anomaly_f1 = f1_from_counts(anomaly_tp, anomaly_fp, anomaly_fn)

    return {
        "fold": fold_index,
        "path": path,
        "target_normal_pixel_fpr": target_fpr,
        "calibration_normal_images": len(calibration_normals),
        "held_out_normal_images": len(held_out_normals),
        "anomaly_images": len(anomaly_rows),
        "calibration_score_samples": int(calibration_scores.size),
        "threshold_from_normal_only": threshold,
        "held_out_normal_fp_pixels": normal_fp,
        "held_out_normal_eligible_pixels": normal_eligible_pixels,
        "held_out_normal_total_pixels": normal_total_pixels,
        "held_out_normal_pixel_fpr_within_mask": (
            normal_fp / float(normal_eligible_pixels) if normal_eligible_pixels else 0.0
        ),
        "held_out_normal_fp_fraction_of_full_image_area": (
            normal_fp / float(normal_total_pixels) if normal_total_pixels else 0.0
        ),
        "held_out_normal_images_with_any_fp": normal_images_with_fp,
        "held_out_normal_image_false_alarm_rate": (
            normal_images_with_fp / float(len(held_out_normals))
            if held_out_normals else 0.0
        ),
        "held_out_normal_mean_fp_fraction_per_image": (
            float(np.mean(normal_fp_image_fractions)) if normal_fp_image_fractions else 0.0
        ),
        "anomaly_tp": anomaly_tp,
        "anomaly_fp": anomaly_fp,
        "anomaly_fn": anomaly_fn,
        "anomaly_pixel_precision": (
            anomaly_tp / float(anomaly_tp + anomaly_fp)
            if anomaly_tp + anomaly_fp else 0.0
        ),
        "anomaly_pixel_recall_micro": (
            anomaly_tp / float(anomaly_tp + anomaly_fn)
            if anomaly_tp + anomaly_fn else 0.0
        ),
        "anomaly_pixel_f1_micro": anomaly_f1,
        "anomaly_pixel_recall_macro": (
            float(np.mean(anomaly_image_recalls)) if anomaly_image_recalls else 0.0
        ),
        "anomaly_pixel_recall_min": (
            float(np.min(anomaly_image_recalls)) if anomaly_image_recalls else 0.0
        ),
        "anomaly_images_with_any_tp": anomaly_images_with_tp,
        "anomaly_gt_pixels": anomaly_gt_pixels,
        "anomaly_gt_retained_by_mask": anomaly_gt_retained,
        "anomaly_gt_mask_coverage": (
            anomaly_gt_retained / float(anomaly_gt_pixels) if anomaly_gt_pixels else None
        ),
        "combined_tp": total_tp,
        "combined_fp_including_held_out_normals": total_fp,
        "combined_fn": total_fn,
        "combined_pixel_precision": (
            total_tp / float(total_tp + total_fp) if total_tp + total_fp else 0.0
        ),
        "combined_pixel_recall": (
            total_tp / float(total_tp + total_fn) if total_tp + total_fn else 0.0
        ),
        "combined_pixel_f1": combined_f1,
        "anomaly_per_image": anomaly_detail,
    }


def run_normal_only_calibration(
    records: list[dict[str, Any]],
    *,
    target_fprs: list[float],
    folds: int = 5,
    seed: int = 42,
    max_samples_per_image: int = 100_000,
) -> dict[str, Any]:
    """Cross-validate thresholds calibrated exclusively on normal validation images."""
    if not target_fprs:
        raise ValueError("At least one target FPR is required")
    if any(not 0.0 < value < 1.0 for value in target_fprs):
        raise ValueError("target FPR values must be strictly between 0 and 1")
    if len(set(target_fprs)) != len(target_fprs):
        raise ValueError("target FPR values must be unique")

    normal_rows = [row for row in records if row.get("label") == "normal"]
    anomaly_rows = [row for row in records if row.get("label") == "anomaly"]
    if not normal_rows or not anomaly_rows:
        raise ValueError("Calibration requires normal and anomalous validation images")
    folds_data = split_normal_folds(normal_rows, folds=folds, seed=seed)

    fold_results: list[dict[str, Any]] = []
    for fold_index, (calibration_normals, held_out_normals) in enumerate(folds_data):
        for path in PATHS:
            for target_fpr in sorted(target_fprs):
                fold_results.append(_evaluate_one_fold(
                    records,
                    calibration_normals,
                    held_out_normals,
                    anomaly_rows,
                    path=path,
                    target_fpr=float(target_fpr),
                    max_samples_per_image=max_samples_per_image,
                    seed=seed,
                    fold_index=fold_index,
                ))

    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in fold_results:
        grouped[(row["path"], row["target_normal_pixel_fpr"])].append(row)

    metric_keys = (
        "threshold_from_normal_only",
        "held_out_normal_pixel_fpr_within_mask",
        "held_out_normal_image_false_alarm_rate",
        "held_out_normal_mean_fp_fraction_per_image",
        "anomaly_pixel_precision",
        "anomaly_pixel_recall_micro",
        "anomaly_pixel_f1_micro",
        "anomaly_pixel_recall_macro",
        "anomaly_pixel_recall_min",
        "anomaly_gt_mask_coverage",
        "combined_pixel_precision",
        "combined_pixel_recall",
        "combined_pixel_f1",
    )
    summary_rows = []
    for (path, target_fpr), rows in sorted(grouped.items()):
        summary = {
            "path": path,
            "target_normal_pixel_fpr": target_fpr,
            "folds": len(rows),
        }
        for key in metric_keys:
            values = [
                float(row[key]) for row in rows if row.get(key) is not None
            ]
            summary[key + "_mean"] = float(np.mean(values)) if values else None
            summary[key + "_std"] = float(np.std(values)) if values else None
        summary["held_out_normal_fp_pixels_mean"] = float(np.mean([
            row["held_out_normal_fp_pixels"] for row in rows
        ]))
        summary["anomaly_images_with_any_tp_mean"] = float(np.mean([
            row["anomaly_images_with_any_tp"] for row in rows
        ]))
        summary_rows.append(summary)

    return {
        "category": "pcb2",
        "split": "val",
        "normal_images": len(normal_rows),
        "anomaly_images": len(anomaly_rows),
        "folds": folds,
        "seed": seed,
        "max_calibration_samples_per_image": max_samples_per_image,
        "target_normal_pixel_fprs": sorted(float(value) for value in target_fprs),
        "paths": list(PATHS),
        "method": (
            "For each fold and mask path, calibrate a score threshold from a deterministic "
            "sample of finite pixels in calibration normal images only. Evaluate on disjoint "
            "held-out normal images and all anomaly validation images. The anomaly labels and "
            "masks are never used to choose the thresholds."
        ),
        "summary": summary_rows,
        "fold_results": fold_results,
        "warning": (
            "Validation-only cross-validation. The anomaly images recur across folds, so "
            "fold results are repeated measurements under different normal-only thresholds, "
            "not independent anomaly test sets. Do not deploy a threshold from this report."
        ),
    }
