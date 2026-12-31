"""Inspect PatchCore raw anomaly maps and thresholded masks on validation data.

This diagnostic reads ONLY the selected category's validation split. It runs
the saved PatchCore checkpoint through Anomalib Engine.predict, exports a
contact sheet (original / ground truth / raw heatmap / default mask), and
computes a validation-only pixel-F1 threshold sweep. The sweep is exploratory:
do not treat the best validation threshold/F1 as an unbiased test result.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from anomalib.data import Folder
from anomalib.data.utils import TestSplitMode, ValSplitMode
from anomalib.engine import Engine
from anomalib.models import Patchcore

from patchcore_metrics import build_patchcore_evaluator
from pcb_foreground import detect_pcb_foreground
from audit_patchcore_foreground_expansion import expand_mask
from patchcore_normal_calibration import run_normal_only_calibration


def to_numpy(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def iter_batches(value: Any) -> Iterator[Any]:
    """Handle Anomalib's flat or nested list return shape."""
    if value is None:
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from iter_batches(item)
        return
    if isinstance(value, dict):
        # A mapping may itself be a single prediction batch.
        if "anomaly_map" in value or "pred_mask" in value:
            yield value
        else:
            for item in value.values():
                yield from iter_batches(item)
        return
    if hasattr(value, "anomaly_map") or hasattr(value, "pred_mask"):
        yield value


def field(batch: Any, name: str) -> Any:
    if isinstance(batch, dict):
        return batch.get(name)
    return getattr(batch, name, None)


def split_batch(value: Any, batch_size: int, field_name: str) -> list[np.ndarray]:
    arr = to_numpy(value)
    if arr is None:
        raise RuntimeError("Prediction batch is missing required field {!r}.".format(field_name))
    arr = np.squeeze(arr)
    if batch_size == 1 and arr.ndim in (2, 3):
        if arr.ndim == 2:
            return [arr]
        if arr.shape[0] == 1:
            return [arr[0]]
    if arr.ndim == 2 and batch_size == 1:
        return [arr]
    if arr.shape[0] != batch_size:
        raise RuntimeError(
            "Field {!r} has shape {} but batch has {} paths.".format(field_name, arr.shape, batch_size)
        )
    return [np.squeeze(arr[index]) for index in range(batch_size)]


def get_font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def fit_image(image: Image.Image, width: int, height: int) -> Image.Image:
    image = image.convert("RGB")
    scale = min(width / image.width, height / image.height)
    size = (max(1, int(round(image.width * scale))), max(1, int(round(image.height * scale))))
    return image.resize(size, Image.Resampling.LANCZOS)


def resize_float_map(anomaly_map: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize continuous anomaly scores with bilinear interpolation before thresholding."""
    resized = Image.fromarray(anomaly_map.astype(np.float32), mode="F").resize(
        size, Image.Resampling.BILINEAR
    )
    return np.asarray(resized, dtype=np.float32)


def heatmap_overlay(
    original: Image.Image,
    anomaly_map: np.ndarray,
    value_range: tuple[float, float],
) -> Image.Image:
    """Render heatmaps using one shared score scale across the validation split."""
    base_image = original.convert("RGB")
    width, height = base_image.size
    if anomaly_map.shape != (height, width):
        values = resize_float_map(anomaly_map, (width, height))
    else:
        values = anomaly_map.astype(np.float32)

    low, high = value_range
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        normalized = np.zeros_like(values, dtype=np.float32)
    else:
        normalized = np.clip((values - low) / (high - low), 0, 1)
    # A compact blue -> yellow -> red heat palette without matplotlib.
    stops = [
        (0.0, (20, 55, 130)),
        (0.35, (25, 180, 210)),
        (0.65, (245, 220, 65)),
        (1.0, (210, 35, 45)),
    ]
    heat = np.zeros((height, width, 3), dtype=np.uint8)
    for idx in range(len(stops) - 1):
        lo, c0 = stops[idx]
        hi, c1 = stops[idx + 1]
        mask = (normalized >= lo) & (normalized <= hi)
        t = ((normalized[mask] - lo) / (hi - lo))[:, None]
        heat[mask] = (np.asarray(c0) * (1 - t) + np.asarray(c1) * t).astype(np.uint8)
    overlay = np.asarray(base_image).astype(np.float32) * 0.48 + heat.astype(np.float32) * 0.52
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB")


def mask_overlay(original: Image.Image, mask: np.ndarray, color: tuple[int, int, int]) -> Image.Image:
    base = np.asarray(original.convert("RGB")).copy()
    mask_image = Image.fromarray((mask.astype(np.uint8) * 255), mode="L").resize(
        (base.shape[1], base.shape[0]), Image.Resampling.NEAREST
    )
    selected = np.asarray(mask_image) > 0
    tint = np.asarray(color, dtype=np.float32)
    base[selected] = np.clip(base[selected].astype(np.float32) * 0.42 + tint * 0.58, 0, 255).astype(np.uint8)
    return Image.fromarray(base, mode="RGB")



def detect_blue_pcb_roi(
    original: Image.Image,
    padding_fraction: float = 0.08,
    hue_min: int = 125,
    hue_max: int = 195,
    min_saturation: int = 55,
    min_value: int = 35,
    top_padding_fraction: float | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int] | None, float, bool]:
    """Estimate a rectangular blue-PCB ROI from input image pixels only.

    Hue follows Pillow's HSV 0..255 convention. Implausible detections return
    a full-frame mask and valid=False, avoiding accidental defect exclusion.
    Ground-truth masks are never used to generate the ROI. When
    top_padding_fraction is supplied, it overrides only the top margin;
    horizontal and bottom margins continue to use padding_fraction.
    """
    if not 0.0 <= padding_fraction <= 0.5:
        raise ValueError("ROI padding fraction must be between 0 and 0.5.")
    if top_padding_fraction is not None and not 0.0 <= top_padding_fraction <= 0.8:
        raise ValueError("ROI top padding fraction must be between 0 and 0.8.")
    if not (0 <= hue_min <= hue_max <= 255):
        raise ValueError("ROI hue bounds must satisfy 0 <= min <= max <= 255.")
    if not (0 <= min_saturation <= 255 and 0 <= min_value <= 255):
        raise ValueError("ROI saturation/value thresholds must be between 0 and 255.")

    hsv = np.asarray(original.convert("HSV"), dtype=np.uint8)
    hue, saturation, value = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    blue_pixels = (
        (hue >= hue_min)
        & (hue <= hue_max)
        & (saturation >= min_saturation)
        & (value >= min_value)
    )
    height, width = blue_pixels.shape
    blue_fraction = float(blue_pixels.mean())

    # Close small gaps caused by components, pins, and silkscreen interruptions.
    binary = Image.fromarray((blue_pixels.astype(np.uint8) * 255), mode="L")
    closed = binary.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.MinFilter(9))
    bbox = closed.getbbox()
    if bbox is None:
        return np.ones((height, width), dtype=bool), None, blue_fraction, False

    left, top, right, bottom = bbox
    box_width, box_height = right - left, bottom - top
    if box_width <= 0 or box_height <= 0:
        return np.ones((height, width), dtype=bool), None, blue_fraction, False

    pad_x = max(3, int(round(box_width * padding_fraction)))
    pad_y_bottom = max(3, int(round(box_height * padding_fraction)))
    pad_y_top = (
        max(3, int(round(box_height * top_padding_fraction)))
        if top_padding_fraction is not None
        else pad_y_bottom
    )
    x0 = max(0, left - pad_x)
    y0 = max(0, top - pad_y_top)
    x1 = min(width, right + pad_x)
    y1 = min(height, bottom + pad_y_bottom)

    roi_width, roi_height = x1 - x0, y1 - y0
    area_fraction = (roi_width * roi_height) / float(width * height)
    aspect_ratio = roi_width / float(max(roi_height, 1))

    # Conservative plausibility checks for this landscape PCB2 image family.
    valid = (
        area_fraction >= 0.05
        and area_fraction <= 0.85
        and 1.0 <= aspect_ratio <= 4.5
        and blue_fraction >= 0.005
    )
    if not valid:
        return np.ones((height, width), dtype=bool), None, blue_fraction, False

    roi = np.zeros((height, width), dtype=bool)
    roi[y0:y1, x0:x1] = True
    return roi, (x0, y0, x1, y1), blue_fraction, True


def draw_roi_outline(original: Image.Image, bbox: tuple[int, int, int, int] | None) -> Image.Image:
    """Draw the image-derived ROI on a copy of the original image."""
    output = original.convert("RGB").copy()
    if bbox is not None:
        draw = ImageDraw.Draw(output)
        draw.rectangle(bbox, outline=(30, 220, 145), width=max(2, output.width // 180))
    return output

def binary_counts(predicted: np.ndarray, truth: np.ndarray) -> tuple[int, int, int, int]:
    pred = predicted.astype(bool)
    gt = truth.astype(bool)
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())
    return tp, fp, fn, tn


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    denominator = 2 * tp + fp + fn
    return float(2 * tp / denominator) if denominator else 0.0


def evaluate_foreground_expansions(
    records: list[dict[str, Any]],
    radii: list[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate expanded image-only foreground masks against fixed model masks.

    The model's default post-processor predictions and validation annotations are
    unchanged. Only the spatial mask used to filter those predictions is expanded.
    """
    summary_rows: list[dict[str, Any]] = []
    per_image_rows: list[dict[str, Any]] = []

    roi_tp = sum(row["default_roi_tp"] for row in records)
    roi_fp = sum(row["default_roi_fp"] for row in records)
    roi_fn = sum(row["default_roi_fn"] for row in records)
    roi_f1 = f1_from_counts(roi_tp, roi_fp, roi_fn)

    base_tp = sum(row["default_foreground_tp"] for row in records)
    base_fp = sum(row["default_foreground_fp"] for row in records)
    base_fn = sum(row["default_foreground_fn"] for row in records)
    base_f1 = f1_from_counts(base_tp, base_fp, base_fn)

    roi_normal_fp = sum(
        row["default_roi_fp"] for row in records if row["label"] == "normal"
    )

    for radius in sorted(radii):
        total_tp = total_fp = total_fn = 0
        normal_fp = anomaly_fp = 0
        gt_total = gt_retained = 0
        anomaly_coverages: list[float] = []
        normal_fg_roi: list[float] = []
        normal_images_with_fp = 0
        anomaly_images_with_tp = 0

        for row in records:
            expanded = expand_mask(
                row["foreground_mask"], radius, row["roi_mask"]
            )
            filtered_prediction = row["default_mask"] & expanded
            tp, fp, fn, tn = binary_counts(filtered_prediction, row["truth"])
            total_tp += tp
            total_fp += fp
            total_fn += fn

            gt_pixels = int(row["truth"].sum())
            retained_gt = int(np.logical_and(row["truth"], expanded).sum())
            if row["label"] == "anomaly":
                gt_total += gt_pixels
                gt_retained += retained_gt
                if gt_pixels:
                    anomaly_coverages.append(retained_gt / float(gt_pixels))
                anomaly_fp += fp
                if tp > 0:
                    anomaly_images_with_tp += 1
            else:
                normal_fp += fp
                roi_pixels = int(row["roi_mask"].sum())
                normal_fg_roi.append(
                    float(expanded.sum() / roi_pixels) if roi_pixels else 1.0
                )
                if fp > 0:
                    normal_images_with_fp += 1

            per_image_rows.append({
                "expansion_px": radius,
                "filename": row["filename"],
                "label": row["label"],
                "gt_pixels": gt_pixels,
                "gt_retained_by_expanded_foreground": retained_gt,
                "gt_foreground_coverage": (
                    float(retained_gt / gt_pixels) if gt_pixels else ""
                ),
                "foreground_pixels": int(expanded.sum()),
                "foreground_fraction_of_roi": (
                    float(expanded.sum() / row["roi_mask"].sum())
                    if row["roi_mask"].sum() else 1.0
                ),
                "prediction_tp": tp,
                "prediction_fp": fp,
                "prediction_fn": fn,
                "prediction_tn": tn,
                "prediction_pixel_f1": f1_from_counts(tp, fp, fn),
            })

        normal_fp_suppressed = roi_normal_fp - normal_fp
        summary_rows.append({
            "additional_expansion_px": radius,
            "effective_nominal_expansion_px": (
                radius + int(records[0]["foreground_stats"].get("dilation_px", 0))
                if records else radius
            ),
            "images": len(records),
            "normal_images": sum(row["label"] == "normal" for row in records),
            "anomaly_images": sum(row["label"] == "anomaly" for row in records),
            "prediction_tp": total_tp,
            "prediction_fp": total_fp,
            "prediction_fn": total_fn,
            "prediction_pixel_f1": f1_from_counts(total_tp, total_fp, total_fn),
            "prediction_precision": (
                float(total_tp / (total_tp + total_fp))
                if total_tp + total_fp else 0.0
            ),
            "prediction_recall": (
                float(total_tp / (total_tp + total_fn))
                if total_tp + total_fn else 0.0
            ),
            "normal_prediction_fp": normal_fp,
            "anomalous_prediction_fp": anomaly_fp,
            "normal_fp_suppressed_vs_roi": normal_fp_suppressed,
            "normal_fp_suppression_rate_vs_roi": (
                float(normal_fp_suppressed / roi_normal_fp)
                if roi_normal_fp else None
            ),
            "normal_images_with_any_fp": normal_images_with_fp,
            "anomaly_images_with_any_tp": anomaly_images_with_tp,
            "anomaly_gt_pixels": gt_total,
            "anomaly_gt_retained_by_foreground": gt_retained,
            "anomaly_gt_foreground_coverage_micro": (
                float(gt_retained / gt_total) if gt_total else None
            ),
            "anomaly_gt_foreground_coverage_min": (
                min(anomaly_coverages) if anomaly_coverages else None
            ),
            "anomaly_gt_foreground_coverage_mean": (
                float(np.mean(anomaly_coverages)) if anomaly_coverages else None
            ),
            "normal_mean_foreground_fraction_of_roi": (
                float(np.mean(normal_fg_roi)) if normal_fg_roi else None
            ),
            "normal_median_foreground_fraction_of_roi": (
                float(np.median(normal_fg_roi)) if normal_fg_roi else None
            ),
            "roi_default_prediction_pixel_f1_baseline": roi_f1,
            "saved_foreground_prediction_pixel_f1_baseline": base_f1,
            "delta_pixel_f1_vs_roi": (
                f1_from_counts(total_tp, total_fp, total_fn) - roi_f1
            ),
            "delta_pixel_f1_vs_saved_foreground": (
                f1_from_counts(total_tp, total_fp, total_fn) - base_f1
            ),
        })

    return summary_rows, per_image_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize PatchCore validation heatmaps and diagnose mask thresholds.")
    parser.add_argument("--dataset", default="api/datasets/forgeguard-patchcore-data")
    parser.add_argument("--category", required=True, help="e.g. pcb2")
    parser.add_argument("--checkpoint", help="Defaults to runs/forgeguard-patchcore/<category>/patchcore.ckpt")
    parser.add_argument(
        "--layers",
        nargs="+",
        choices=("layer1", "layer2", "layer3", "layer4"),
        default=None,
        help=(
            "PatchCore feature layers. When omitted, these are read from the "
            "experiment_config.json beside the checkpoint; legacy checkpoints "
            "fall back to layer2 + layer3."
        ),
    )
    parser.add_argument(
        "--coreset-ratio",
        type=float,
        default=None,
        help="Override the checkpoint experiment config only for legacy checkpoints without metadata.",
    )
    parser.add_argument(
        "--num-neighbors",
        type=int,
        default=None,
        help="Override the checkpoint experiment config only for legacy checkpoints without metadata.",
    )
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--samples-per-class", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", help="Defaults to runs/forgeguard-patchcore/<category>/diagnostics")
    parser.add_argument("--pcb-roi", action="store_true", help="Compare full-frame predictions with an image-only blue-PCB ROI heuristic (diagnostic only).")
    parser.add_argument("--roi-padding", type=float, default=0.08, help="Horizontal, left/right and bottom padding fraction around detected blue-board bounding box.")
    parser.add_argument("--roi-top-padding", type=float, default=None, help="Optional asymmetric top padding fraction relative to raw blue-board bbox height (diagnostic only).")
    parser.add_argument("--roi-hue-min", type=int, default=125, help="Pillow HSV hue lower bound for blue PCB pixels.")
    parser.add_argument("--roi-hue-max", type=int, default=195, help="Pillow HSV hue upper bound for blue PCB pixels.")
    parser.add_argument("--roi-min-saturation", type=int, default=55, help="Minimum Pillow HSV saturation for blue PCB pixels.")
    parser.add_argument("--roi-min-value", type=int, default=35, help="Minimum Pillow HSV value for blue PCB pixels.")
    parser.add_argument("--pcb-foreground", action="store_true", help="Apply diagnostic-only image-based GrabCut foreground masking inside the PCB ROI.")
    parser.add_argument("--foreground-max-dimension", type=int, default=640, help="Longest image dimension used for GrabCut; mask is resized back to native resolution.")
    parser.add_argument("--foreground-dilation-px", type=int, default=7, help="Safety dilation radius in native-resolution pixels.")
    parser.add_argument("--grabcut-iterations", type=int, default=5, help="Number of GrabCut refinement iterations.")
    parser.add_argument(
        "--foreground-expansions",
        nargs="+",
        type=int,
        default=None,
        help=(
            "Optional additional native-resolution elliptical expansion radii to evaluate "
            "against the model's default prediction masks on validation only. Requires "
            "--pcb-foreground and --pcb-roi; include 0 as the saved-mask baseline."
        ),
    )
    parser.add_argument(
        "--normal-calibration-target-fprs",
        nargs="+",
        type=float,
        default=None,
        help="Optional normal-only cross-validated target pixel FPRs, e.g. 0.001 0.0025 0.005 0.01.",
    )
    parser.add_argument(
        "--normal-calibration-folds",
        type=int,
        default=5,
        help="Number of folds for normal-only calibration/evaluation (default: 5).",
    )
    parser.add_argument(
        "--normal-calibration-samples-per-image",
        type=int,
        default=100000,
        help="Maximum deterministic score pixels sampled from each calibration normal image.",
    )
    args = parser.parse_args()
    if args.roi_top_padding is not None and not 0.0 <= args.roi_top_padding <= 0.8:
        parser.error("--roi-top-padding must be between 0 and 0.8.")
    if args.foreground_max_dimension < 128 or args.foreground_dilation_px < 0 or args.grabcut_iterations < 1:
        parser.error("foreground max dimension must be >=128, dilation non-negative, and GrabCut iterations positive.")
    if args.pcb_foreground and not args.pcb_roi:
        parser.error("--pcb-foreground requires --pcb-roi.")
    if args.pcb_foreground and args.category.lower() != "pcb2":
        parser.error("--pcb-foreground is currently an experimental PCB2-only diagnostic.")
    if args.pcb_roi and args.category.lower() != "pcb2":
        parser.error("--pcb-roi is an experimental blue-board heuristic intended only for the pcb2 category.")
    if args.foreground_expansions is not None:
        if not args.pcb_foreground or not args.pcb_roi:
            parser.error("--foreground-expansions requires both --pcb-foreground and --pcb-roi.")
        if 0 not in args.foreground_expansions:
            parser.error("--foreground-expansions must include 0 as the saved-mask baseline.")
        if any(value < 0 or value > 160 for value in args.foreground_expansions):
            parser.error("--foreground-expansions values must be between 0 and 160.")
        if len(set(args.foreground_expansions)) != len(args.foreground_expansions):
            parser.error("--foreground-expansions values must be unique.")
    if args.normal_calibration_target_fprs is not None:
        if not args.pcb_roi or not args.pcb_foreground:
            parser.error("--normal-calibration-target-fprs requires both --pcb-roi and --pcb-foreground.")
        if not 2 <= args.normal_calibration_folds <= 90:
            parser.error("--normal-calibration-folds must be between 2 and 90.")
        if args.normal_calibration_samples_per_image < 1000:
            parser.error("--normal-calibration-samples-per-image must be >= 1000.")
        if any(not 0.0 < value < 1.0 for value in args.normal_calibration_target_fprs):
            parser.error("normal calibration target FPRs must be strictly between 0 and 1.")
        if len(set(args.normal_calibration_target_fprs)) != len(args.normal_calibration_target_fprs):
            parser.error("normal calibration target FPRs must be unique.")

    root = Path(args.dataset).expanduser().resolve()
    category_root = root / args.category
    checkpoint = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else (
        Path("runs/forgeguard-patchcore") / args.category / "patchcore.ckpt"
    ).resolve()
    output = Path(args.output).expanduser().resolve() if args.output else (
        Path("runs/forgeguard-patchcore") / args.category / "diagnostics"
    ).resolve()

    # A checkpoint's feature extractor and coreset dimensions depend on the
    # exact model configuration used during training. The training script
    # writes this metadata beside its manual checkpoint. Infer it automatically
    # so layer2-only/layer3-only checkpoints are never restored into layer2+3.
    experiment_config_path = checkpoint.parent / "experiment_config.json"
    experiment_config: dict[str, Any] = {}
    if experiment_config_path.is_file():
        try:
            with experiment_config_path.open("r", encoding="utf-8") as stream:
                loaded_config = json.load(stream)
            if not isinstance(loaded_config, dict):
                parser.error(
                    "Checkpoint experiment_config.json must contain a JSON object: {}".format(
                        experiment_config_path
                    )
                )
            experiment_config = loaded_config
        except json.JSONDecodeError as exc:
            parser.error(
                "Could not parse checkpoint experiment config {}: {}".format(
                    experiment_config_path, exc
                )
            )

    saved_backbone = experiment_config.get("backbone", "wide_resnet50_2")
    if saved_backbone != "wide_resnet50_2":
        parser.error(
            "Checkpoint metadata specifies backbone {!r}, but this diagnostic "
            "currently constructs 'wide_resnet50_2'.".format(saved_backbone)
        )

    saved_layers = experiment_config.get("layers", ["layer2", "layer3"])
    selected_layers = list(args.layers) if args.layers is not None else list(saved_layers)
    if args.layers is not None and experiment_config:
        if selected_layers != list(saved_layers):
            parser.error(
                "--layers {} does not match the checkpoint's saved feature layers {}. "
                "Use the matching checkpoint or retrain with the requested layers.".format(
                    selected_layers, saved_layers
                )
            )
    layer_order = ["layer1", "layer2", "layer3", "layer4"]
    if (
        not selected_layers
        or len(set(selected_layers)) != len(selected_layers)
        or selected_layers != sorted(selected_layers, key=layer_order.index)
    ):
        parser.error("Checkpoint feature layers must be unique and in ascending layer order.")

    saved_coreset_ratio = float(experiment_config.get("coreset_sampling_ratio", 0.05))
    saved_num_neighbors = int(experiment_config.get("num_neighbors", 9))
    coreset_ratio = (
        float(args.coreset_ratio) if args.coreset_ratio is not None else saved_coreset_ratio
    )
    num_neighbors = (
        int(args.num_neighbors) if args.num_neighbors is not None else saved_num_neighbors
    )
    if experiment_config and args.coreset_ratio is not None and coreset_ratio != saved_coreset_ratio:
        parser.error("--coreset-ratio does not match the checkpoint experiment_config.json.")
    if experiment_config and args.num_neighbors is not None and num_neighbors != saved_num_neighbors:
        parser.error("--num-neighbors does not match the checkpoint experiment_config.json.")
    if not 0.001 <= coreset_ratio <= 1.0 or num_neighbors < 1:
        parser.error("Checkpoint coreset ratio or neighbor count is invalid.")

    print("Checkpoint experiment config:", experiment_config_path if experiment_config else "not found; using legacy defaults")
    print("Resolved PatchCore backbone:", saved_backbone)
    print("Resolved PatchCore feature layers:", selected_layers)
    print("Resolved coreset ratio:", coreset_ratio)
    print("Resolved nearest neighbors:", num_neighbors)

    required = [
        category_root / "train" / "good",
        category_root / "val" / "good",
        category_root / "val" / "bad",
        category_root / "val" / "ground_truth",
    ]
    for path in required:
        if not path.is_dir():
            raise FileNotFoundError("Required validation folder missing: {}".format(path))
    if not checkpoint.is_file():
        raise FileNotFoundError("PatchCore checkpoint not found: {}".format(checkpoint))
    if args.batch_size < 1 or args.workers < 0 or args.samples_per_class < 1:
        raise ValueError("batch-size and samples-per-class must be positive; workers cannot be negative.")

    datamodule = Folder(
        name="forgeguard_visa_{}_diagnostics".format(args.category),
        root=category_root,
        normal_dir="train/good",
        normal_test_dir="val/good",
        abnormal_dir="val/bad",
        mask_dir="val/ground_truth",
        train_batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        num_workers=args.workers,
        test_split_mode=TestSplitMode.FROM_DIR,
        val_split_mode=ValSplitMode.SAME_AS_TEST,
        seed=args.seed,
    )
    datamodule.setup()
    test_loader = datamodule.test_dataloader()

    model = Patchcore(
        backbone=saved_backbone,
        layers=selected_layers,
        pre_trained=True,
        coreset_sampling_ratio=coreset_ratio,
        num_neighbors=num_neighbors,
        precision="float32",
        evaluator=build_patchcore_evaluator(),
    )
    # Anomalib/Lightning installs a ModelCheckpoint callback by default.
    # Keep checkpointing enabled so Engine.predict does not reject that callback.
    engine = Engine(
        accelerator=args.device,
        devices=1,
        default_root_dir=str(output),
        logger=False,
        enable_checkpointing=True,
    )

    print("PatchCore validation diagnostics")
    print("Category:", args.category)
    print("Checkpoint:", checkpoint)
    print("Device:", args.device)
    print("Validation normal images:", len(list((category_root / "val" / "good").glob("*"))))
    print("Validation anomaly images:", len(list((category_root / "val" / "bad").glob("*"))))
    print("Held-out test split: NOT USED")
    print("Running Anomalib Engine.predict on the validation test_dataloader...")

    predictions = engine.predict(
        model=model,
        dataloaders=test_loader,
        ckpt_path=str(checkpoint),
        return_predictions=True,
    )
    batches = list(iter_batches(predictions))
    if not batches:
        raise RuntimeError(
            "Anomalib returned no prediction batches. Check the checkpoint and Anomalib version."
        )

    records: list[dict[str, Any]] = []
    for batch in batches:
        paths_value = field(batch, "image_path")
        if paths_value is None:
            raise RuntimeError("Prediction batches did not include image_path.")
        if isinstance(paths_value, (str, Path)):
            image_paths = [str(paths_value)]
        else:
            image_paths = [str(path) for path in paths_value]

        batch_size = len(image_paths)
        anomaly_maps = split_batch(field(batch, "anomaly_map"), batch_size, "anomaly_map")
        default_masks = split_batch(field(batch, "pred_mask"), batch_size, "pred_mask")

        for index, image_path_text in enumerate(image_paths):
            image_path = Path(image_path_text)
            mask_path = category_root / "val" / "ground_truth" / (image_path.stem + ".png")

            with Image.open(image_path) as image:
                original = image.convert("RGB")

            # Normal VisA images have an implicit all-zero mask; anomalous
            # images must have an explicit ground-truth mask.
            split_label = image_path.parent.name
            if split_label not in {"good", "bad"}:
                raise RuntimeError(
                    "Unexpected validation image folder {!r} for {}".format(split_label, image_path)
                )

            if mask_path.is_file():
                with Image.open(mask_path) as mask_image:
                    truth_image = mask_image.convert("L").resize(
                        original.size, Image.Resampling.NEAREST
                    )
                    truth = np.asarray(truth_image) > 0
            elif split_label == "good":
                truth = np.zeros((original.height, original.width), dtype=bool)
            else:
                raise FileNotFoundError(
                    "Anomalous validation image is missing its ground-truth mask: {} -> {}".format(
                        image_path, mask_path
                    )
                )
            anomaly_map = anomaly_maps[index].astype(np.float32)
            default_mask = default_masks[index] > 0
            if anomaly_map.ndim != 2 or default_mask.ndim != 2:
                raise RuntimeError(
                    "Expected 2D anomaly map and mask. Got map {}, mask {} for {}".format(
                        anomaly_map.shape, default_mask.shape, image_path
                    )
                )

            # Compare at native image/mask resolution. Continuous anomaly scores
            # must be bilinearly resized BEFORE thresholding.
            anomaly_map_native = resize_float_map(anomaly_map, original.size)
            if args.pcb_roi:
                roi_mask, roi_bbox, roi_blue_fraction, roi_valid = detect_blue_pcb_roi(
                    original,
                    padding_fraction=args.roi_padding,
                    hue_min=args.roi_hue_min,
                    hue_max=args.roi_hue_max,
                    min_saturation=args.roi_min_saturation,
                    min_value=args.roi_min_value,
                    top_padding_fraction=args.roi_top_padding,
                )
            else:
                roi_mask = np.ones_like(truth, dtype=bool)
                roi_bbox, roi_blue_fraction, roi_valid = None, 0.0, False

            if args.pcb_foreground:
                foreground_mask, foreground_stats = detect_pcb_foreground(
                    original,
                    roi_mask,
                    hue_min=args.roi_hue_min,
                    hue_max=args.roi_hue_max,
                    min_saturation=args.roi_min_saturation,
                    min_value=args.roi_min_value,
                    max_dimension=args.foreground_max_dimension,
                    grabcut_iterations=args.grabcut_iterations,
                    dilation_px=args.foreground_dilation_px,
                )
            else:
                foreground_mask = roi_mask.copy()
                foreground_stats = {
                    "valid": False,
                    "fallback": True,
                    "fallback_reason": "foreground_diagnostic_disabled",
                    "foreground_area_fraction": float(foreground_mask.mean()),
                    "foreground_fraction_of_roi": 1.0,
                    "blue_seed_pixels": 0,
                    "blue_seed_retention": 0.0,
                    "method": "disabled",
                }

            if default_mask.shape != truth.shape:
                default_mask = np.asarray(
                    Image.fromarray(default_mask.astype(np.uint8) * 255, mode="L").resize(
                        (truth.shape[1], truth.shape[0]), Image.Resampling.NEAREST
                    )
                ) > 0

            tp, fp, fn, tn = binary_counts(default_mask, truth)
            roi_default_mask = default_mask & roi_mask
            roi_tp, roi_fp, roi_fn, roi_tn = binary_counts(roi_default_mask, truth)
            foreground_default_mask = default_mask & foreground_mask
            foreground_tp, foreground_fp, foreground_fn, foreground_tn = binary_counts(
                foreground_default_mask, truth
            )
            foreground_gt_inside = int(np.logical_and(truth, foreground_mask).sum())
            foreground_gt_outside = int(np.logical_and(truth, ~foreground_mask).sum())
            foreground_fp_suppressed = int(
                np.logical_and(roi_default_mask, ~foreground_mask & ~truth).sum()
            )
            gt_inside_roi = int(np.logical_and(truth, roi_mask).sum())
            gt_outside_roi = int(np.logical_and(truth, ~roi_mask).sum())
            fp_outside_roi = int(np.logical_and(default_mask, ~roi_mask & ~truth).sum())
            label = "anomaly" if split_label == "bad" else "normal"

            # Compare continuous PatchCore scores inside annotated defect pixels
            # against non-defect pixels within the image-derived ROI. This helps
            # distinguish weak feature separation from an unsuitable default mask
            # threshold. Ground-truth masks are used for evaluation only.
            finite_roi = roi_mask & np.isfinite(anomaly_map_native)
            gt_score_values = anomaly_map_native[finite_roi & truth].astype(np.float64)
            non_gt_score_values = anomaly_map_native[finite_roi & ~truth].astype(np.float64)

            def score_percentile(values: np.ndarray, q: float) -> float | str:
                return float(np.percentile(values, q)) if values.size else ""

            gt_score_mean = float(np.mean(gt_score_values)) if gt_score_values.size else ""
            gt_score_median = score_percentile(gt_score_values, 50)
            gt_score_p90 = score_percentile(gt_score_values, 90)
            gt_score_p95 = score_percentile(gt_score_values, 95)
            gt_score_p99 = score_percentile(gt_score_values, 99)
            gt_score_max = float(np.max(gt_score_values)) if gt_score_values.size else ""
            non_gt_roi_score_p95 = score_percentile(non_gt_score_values, 95)
            non_gt_roi_score_p99 = score_percentile(non_gt_score_values, 99)
            gt_fraction_above_non_gt_p95 = (
                float(np.mean(gt_score_values > non_gt_roi_score_p95))
                if gt_score_values.size and non_gt_score_values.size else ""
            )
            gt_fraction_above_non_gt_p99 = (
                float(np.mean(gt_score_values > non_gt_roi_score_p99))
                if gt_score_values.size and non_gt_score_values.size else ""
            )

            records.append({
                "category": args.category,
                "filename": image_path.name,
                "image_path": str(image_path),
                "label": label,
                "image_score": float(np.max(anomaly_map)),
                "anomaly_map_height": int(anomaly_map.shape[0]),
                "anomaly_map_width": int(anomaly_map.shape[1]),
                "native_height": int(truth.shape[0]),
                "native_width": int(truth.shape[1]),
                "anomaly_map_min": float(np.nanmin(anomaly_map_native)),
                "anomaly_map_max": float(np.nanmax(anomaly_map_native)),
                "gt_pixels": int(truth.sum()),
                "default_pred_pixels": int(default_mask.sum()),
                "default_tp": tp,
                "default_fp": fp,
                "default_fn": fn,
                "default_tn": tn,
                "default_pixel_f1": f1_from_counts(tp, fp, fn),
                "roi_enabled": bool(args.pcb_roi),
                "roi_valid": bool(roi_valid),
                "roi_bbox": roi_bbox,
                "roi_area_fraction": float(roi_mask.mean()) if args.pcb_roi else 1.0,
                "roi_blue_pixel_fraction": float(roi_blue_fraction),
                "gt_inside_roi_pixels": gt_inside_roi,
                "gt_outside_roi_pixels": gt_outside_roi,
                "gt_roi_coverage": (gt_inside_roi / float(truth.sum())) if truth.any() else "",
                "default_roi_tp": roi_tp,
                "default_roi_fp": roi_fp,
                "default_roi_fn": roi_fn,
                "default_roi_tn": roi_tn,
                "default_roi_pixel_f1": f1_from_counts(roi_tp, roi_fp, roi_fn),
                "foreground_enabled": bool(args.pcb_foreground),
                "foreground_valid": bool(foreground_stats["valid"]) if args.pcb_foreground else False,
                "foreground_fallback": bool(foreground_stats["fallback"]) if args.pcb_foreground else False,
                "foreground_fallback_reason": foreground_stats["fallback_reason"],
                "foreground_area_fraction": float(foreground_mask.mean()),
                "foreground_fraction_of_roi": float(foreground_stats["foreground_fraction_of_roi"]),
                "foreground_blue_seed_pixels": int(foreground_stats["blue_seed_pixels"]),
                "foreground_blue_seed_retention": float(foreground_stats["blue_seed_retention"]),
                "gt_inside_foreground_pixels": foreground_gt_inside,
                "gt_outside_foreground_pixels": foreground_gt_outside,
                "gt_foreground_coverage": (
                    foreground_gt_inside / float(truth.sum()) if truth.any() else ""
                ),
                "default_foreground_tp": foreground_tp,
                "default_foreground_fp": foreground_fp,
                "default_foreground_fn": foreground_fn,
                "default_foreground_tn": foreground_tn,
                "default_foreground_pixel_f1": f1_from_counts(
                    foreground_tp, foreground_fp, foreground_fn
                ),
                "foreground_fp_suppressed_vs_roi": foreground_fp_suppressed,
                "gt_score_mean": gt_score_mean,
                "gt_score_median": gt_score_median,
                "gt_score_p90": gt_score_p90,
                "gt_score_p95": gt_score_p95,
                "gt_score_p99": gt_score_p99,
                "gt_score_max": gt_score_max,
                "non_gt_roi_score_p95": non_gt_roi_score_p95,
                "non_gt_roi_score_p99": non_gt_roi_score_p99,
                "gt_fraction_above_non_gt_p95": gt_fraction_above_non_gt_p95,
                "gt_fraction_above_non_gt_p99": gt_fraction_above_non_gt_p99,
                "fp_outside_roi_removed": fp_outside_roi,
                "roi_mask": roi_mask,
                "roi_default_mask": roi_default_mask,
                "foreground_mask": foreground_mask,
                "foreground_default_mask": foreground_default_mask,
                "foreground_stats": foreground_stats,
                "anomaly_map": anomaly_map,
                "anomaly_map_native": anomaly_map_native,
                "truth": truth,
                "default_mask": default_mask,
                "original": original,
            })

    # Global default post-processor mask metrics.
    default_tp = sum(row["default_tp"] for row in records)
    default_fp = sum(row["default_fp"] for row in records)
    default_fn = sum(row["default_fn"] for row in records)
    default_f1 = f1_from_counts(default_tp, default_fp, default_fn)

    roi_default_tp = sum(row["default_roi_tp"] for row in records)
    roi_default_fp = sum(row["default_roi_fp"] for row in records)
    roi_default_fn = sum(row["default_roi_fn"] for row in records)
    roi_default_f1 = f1_from_counts(roi_default_tp, roi_default_fp, roi_default_fn)
    roi_valid_count = sum(bool(row["roi_valid"]) for row in records) if args.pcb_roi else 0
    roi_anomaly_rows = [row for row in records if row["label"] == "anomaly"]
    roi_valid_anomaly_rows = [row for row in roi_anomaly_rows if row["roi_valid"]]
    roi_invalid_anomaly_count = len(roi_anomaly_rows) - len(roi_valid_anomaly_rows)
    roi_gt_total = sum(row["gt_pixels"] for row in roi_valid_anomaly_rows)
    roi_gt_inside_total = sum(row["gt_inside_roi_pixels"] for row in roi_valid_anomaly_rows)
    roi_gt_coverage_micro = (roi_gt_inside_total / float(roi_gt_total)) if roi_gt_total else None
    roi_mean_valid_area = (
        float(np.mean([row["roi_area_fraction"] for row in records if row["roi_valid"]]))
        if roi_valid_count else None
    )
    roi_normal_fp_suppressed = sum(
        row["fp_outside_roi_removed"] for row in records if row["label"] == "normal"
    )
    roi_all_fp_suppressed = sum(row["fp_outside_roi_removed"] for row in records)
    normal_rows = [row for row in records if row["label"] == "normal"]
    anomaly_rows = [row for row in records if row["label"] == "anomaly"]
    roi_normal_fp_total = sum(row["default_roi_fp"] for row in normal_rows)
    roi_anomaly_fp_total = sum(row["default_roi_fp"] for row in anomaly_rows)
    foreground_tp = sum(row["default_foreground_tp"] for row in records)
    foreground_fp = sum(row["default_foreground_fp"] for row in records)
    foreground_fn = sum(row["default_foreground_fn"] for row in records)
    foreground_f1 = f1_from_counts(foreground_tp, foreground_fp, foreground_fn)
    foreground_valid_count = sum(bool(row["foreground_valid"]) for row in records) if args.pcb_foreground else 0
    foreground_fallback_count = sum(bool(row["foreground_fallback"]) for row in records) if args.pcb_foreground else 0
    foreground_anomaly_rows = [
        row for row in anomaly_rows if row["foreground_valid"]
    ] if args.pcb_foreground else []
    foreground_gt_total = sum(row["gt_pixels"] for row in foreground_anomaly_rows)
    foreground_gt_inside_total = sum(row["gt_inside_foreground_pixels"] for row in foreground_anomaly_rows)
    foreground_gt_coverage_micro = (
        foreground_gt_inside_total / float(foreground_gt_total)
    ) if foreground_gt_total else None
    foreground_invalid_anomaly_count = (
        len(anomaly_rows) - len(foreground_anomaly_rows)
        if args.pcb_foreground else 0
    )
    foreground_mean_area = (
        float(np.mean([row["foreground_area_fraction"] for row in records]))
        if args.pcb_foreground and records else None
    )
    foreground_mean_valid_area = (
        float(np.mean([
            row["foreground_area_fraction"] for row in records
            if row["foreground_valid"]
        ]))
        if foreground_valid_count else None
    )
    foreground_fallback_reasons: dict[str, int] = {}
    if args.pcb_foreground:
        for row in records:
            if row["foreground_fallback"]:
                reason = row["foreground_fallback_reason"] or "unspecified"
                foreground_fallback_reasons[reason] = (
                    foreground_fallback_reasons.get(reason, 0) + 1
                )
    foreground_normal_fp = sum(row["default_foreground_fp"] for row in normal_rows)
    foreground_anomaly_fp = sum(row["default_foreground_fp"] for row in anomaly_rows)
    foreground_normal_fp_suppressed = sum(
        row["foreground_fp_suppressed_vs_roi"] for row in normal_rows
    )
    foreground_zero_tp_anomalies = [
        row["filename"] for row in anomaly_rows if row["default_foreground_tp"] == 0
    ]
    zero_tp_anomaly_filenames = [
        row["filename"] for row in anomaly_rows if row["default_roi_tp"] == 0
    ]

    # Threshold continuous scores only after bilinear upsampling to native size.
    finite_values = np.concatenate([
        row["anomaly_map_native"][np.isfinite(row["anomaly_map_native"])].ravel()
        for row in records if np.isfinite(row["anomaly_map_native"]).any()
    ])
    quantiles = np.linspace(0.50, 0.9999, 50)
    thresholds = sorted({float(np.quantile(finite_values, q)) for q in quantiles})

    normal_calibration_report: dict[str, Any] | None = None
    if args.normal_calibration_target_fprs is not None:
        normal_calibration_report = run_normal_only_calibration(
            records,
            target_fprs=args.normal_calibration_target_fprs,
            folds=args.normal_calibration_folds,
            seed=args.seed,
            max_samples_per_image=args.normal_calibration_samples_per_image,
        )
        calibration_dir = output / "normal_only_threshold_calibration"
        calibration_dir.mkdir(parents=True, exist_ok=True)
        with (calibration_dir / "summary.json").open("w", encoding="utf-8") as stream:
            json.dump(normal_calibration_report, stream, indent=2)
        import csv
        summary_rows = normal_calibration_report["summary"]
        if summary_rows:
            with (calibration_dir / "summary.csv").open(
                "w", encoding="utf-8", newline=""
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0].keys()))
                writer.writeheader()
                writer.writerows(summary_rows)
        fold_rows = [
            {key: value for key, value in row.items() if key != "anomaly_per_image"}
            for row in normal_calibration_report["fold_results"]
        ]
        if fold_rows:
            with (calibration_dir / "fold_results.csv").open(
                "w", encoding="utf-8", newline=""
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=list(fold_rows[0].keys()))
                writer.writeheader()
                writer.writerows(fold_rows)

    foreground_expansion_summary: list[dict[str, Any]] = []
    foreground_expansion_per_image: list[dict[str, Any]] = []
    if args.foreground_expansions is not None:
        foreground_expansion_summary, foreground_expansion_per_image = (
            evaluate_foreground_expansions(records, args.foreground_expansions)
        )
        expansion_dir = output / "foreground_expansion_prediction_audit"
        expansion_dir.mkdir(parents=True, exist_ok=True)
        with (expansion_dir / "summary.json").open("w", encoding="utf-8") as stream:
            json.dump({
                "category": args.category,
                "split": "val",
                "checkpoint": str(checkpoint),
                "method": (
                    "Anomalib default post-processor binary predictions filtered by "
                    "image-only GrabCut foreground masks expanded by OpenCV elliptical "
                    "dilation and clipped to the image-only PCB ROI."
                ),
                "expansion_summary": foreground_expansion_summary,
                "warning": (
                    "Validation-only diagnostic. Do not treat this result as unbiased "
                    "test performance or deploy the selected radius without independent evaluation."
                ),
            }, stream, indent=2)
        if foreground_expansion_per_image:
            with (expansion_dir / "per_image.csv").open(
                "w", encoding="utf-8", newline=""
            ) as stream:
                import csv
                writer = csv.DictWriter(
                    stream, fieldnames=list(foreground_expansion_per_image[0].keys())
                )
                writer.writeheader()
                writer.writerows(foreground_expansion_per_image)

    # Use one robust score range for every map in this category's contact sheets.
    heatmap_range = (
        float(np.quantile(finite_values, 0.01)),
        float(np.quantile(finite_values, 0.995)),
    )
    sweep: list[dict[str, float]] = []
    for threshold in thresholds:
        tp = fp = fn = 0
        roi_tp = roi_fp = roi_fn = 0
        foreground_tp_sweep = foreground_fp_sweep = foreground_fn_sweep = 0
        for row in records:
            pred = row["anomaly_map_native"] >= threshold
            truth = row["truth"]
            one_tp, one_fp, one_fn, _ = binary_counts(pred, truth)
            tp += one_tp
            fp += one_fp
            fn += one_fn
            roi_pred = pred & row["roi_mask"]
            one_roi_tp, one_roi_fp, one_roi_fn, _ = binary_counts(roi_pred, truth)
            roi_tp += one_roi_tp
            roi_fp += one_roi_fp
            roi_fn += one_roi_fn
            foreground_pred = pred & row["foreground_mask"]
            one_fg_tp, one_fg_fp, one_fg_fn, _ = binary_counts(
                foreground_pred, truth
            )
            foreground_tp_sweep += one_fg_tp
            foreground_fp_sweep += one_fg_fp
            foreground_fn_sweep += one_fg_fn
        sweep_row = {
            "threshold": threshold,
            "pixel_f1": f1_from_counts(tp, fp, fn),
            "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
            "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        }
        if args.pcb_roi:
            sweep_row.update({
                "roi_pixel_f1": f1_from_counts(roi_tp, roi_fp, roi_fn),
                "roi_precision": float(roi_tp / (roi_tp + roi_fp)) if roi_tp + roi_fp else 0.0,
                "roi_recall": float(roi_tp / (roi_tp + roi_fn)) if roi_tp + roi_fn else 0.0,
            })
        if args.pcb_foreground:
            sweep_row.update({
                "foreground_pixel_f1": f1_from_counts(
                    foreground_tp_sweep, foreground_fp_sweep, foreground_fn_sweep
                ),
                "foreground_precision": (
                    float(foreground_tp_sweep / (foreground_tp_sweep + foreground_fp_sweep))
                    if foreground_tp_sweep + foreground_fp_sweep else 0.0
                ),
                "foreground_recall": (
                    float(foreground_tp_sweep / (foreground_tp_sweep + foreground_fn_sweep))
                    if foreground_tp_sweep + foreground_fn_sweep else 0.0
                ),
            })
        sweep.append(sweep_row)

    output.mkdir(parents=True, exist_ok=True)
    if args.pcb_foreground:
        foreground_mask_dir = output / "foreground_masks"
        foreground_mask_dir.mkdir(parents=True, exist_ok=True)
        for row in records:
            mask_image = Image.fromarray(
                row["foreground_mask"].astype(np.uint8) * 255, mode="L"
            )
            mask_image.save(foreground_mask_dir / "{}_foreground.png".format(
                Path(row["filename"]).stem
            ))

    with (output / "per_image.csv").open("w", encoding="utf-8", newline="") as stream:
        import csv
        writer = csv.DictWriter(stream, fieldnames=[
            "category", "filename", "label", "image_score", "gt_pixels",
            "default_pred_pixels", "default_tp", "default_fp", "default_fn",
            "default_tn", "default_pixel_f1", "anomaly_map_height",
            "anomaly_map_width", "native_height", "native_width",
            "anomaly_map_min", "anomaly_map_max", "roi_enabled", "roi_valid",
            "roi_bbox", "roi_area_fraction", "roi_blue_pixel_fraction",
            "gt_inside_roi_pixels", "gt_outside_roi_pixels", "gt_roi_coverage",
            "default_roi_tp", "default_roi_fp", "default_roi_fn", "default_roi_tn",
            "default_roi_pixel_f1",
            "foreground_enabled", "foreground_valid", "foreground_fallback",
            "foreground_fallback_reason", "foreground_area_fraction",
            "foreground_fraction_of_roi", "foreground_blue_seed_pixels",
            "foreground_blue_seed_retention", "gt_inside_foreground_pixels",
            "gt_outside_foreground_pixels", "gt_foreground_coverage",
            "default_foreground_tp", "default_foreground_fp",
            "default_foreground_fn", "default_foreground_tn",
            "default_foreground_pixel_f1", "foreground_fp_suppressed_vs_roi",
            "gt_score_mean", "gt_score_median", "gt_score_p90", "gt_score_p95",
            "gt_score_p99", "gt_score_max", "non_gt_roi_score_p95",
            "non_gt_roi_score_p99", "gt_fraction_above_non_gt_p95",
            "gt_fraction_above_non_gt_p99", "fp_outside_roi_removed",
        ])
        writer.writeheader()
        for row in records:
            csv_row = {key: row[key] for key in writer.fieldnames}
            bbox = row["roi_bbox"]
            csv_row["roi_bbox"] = "" if bbox is None else ",".join(str(value) for value in bbox)
            writer.writerow(csv_row)

    # Compact score-separation report: anomaly rows compare GT defect pixels
    # with non-GT pixels in the ROI; normal rows report the ROI score tail.
    score_fields = [
        "filename", "label", "image_score", "gt_pixels",
        "default_roi_tp", "default_roi_fn", "default_roi_pixel_f1",
        "gt_score_mean", "gt_score_median", "gt_score_p90", "gt_score_p95",
        "gt_score_p99", "gt_score_max", "non_gt_roi_score_p95",
        "non_gt_roi_score_p99", "gt_fraction_above_non_gt_p95",
        "gt_fraction_above_non_gt_p99"
    ]
    with (output / "score_separation_by_image.csv").open("w", encoding="utf-8", newline="") as stream:
        import csv
        writer = csv.DictWriter(stream, fieldnames=score_fields)
        writer.writeheader()
        for row in sorted(records, key=lambda item: (item["label"], item["filename"])):
            writer.writerow({key: row[key] for key in score_fields})

    summary = {
        "category": args.category,
        "split": "val",
        "images": len(records),
        "anomaly_images": sum(row["label"] == "anomaly" for row in records),
        "normal_images": sum(row["label"] == "normal" for row in records),
        "default_postprocessor_pixel_f1_micro": default_f1,
        "default_tp": default_tp,
        "default_fp": default_fp,
        "default_fn": default_fn,
        "pcb_roi_enabled": bool(args.pcb_roi),
        "pcb_roi_detector": "Pillow HSV blue-pixel bounding box with morphological closing and configurable padding; derived only from original image pixels",
        "pcb_roi_parameters": {
            "padding_fraction_sides_and_bottom": args.roi_padding,
            "top_padding_fraction": args.roi_top_padding,
            "pillow_hsv_hue_min": args.roi_hue_min,
            "pillow_hsv_hue_max": args.roi_hue_max,
            "min_saturation": args.roi_min_saturation,
            "min_value": args.roi_min_value,
        } if args.pcb_roi else None,
        "pcb_roi_valid_detections": roi_valid_count if args.pcb_roi else None,
        "pcb_roi_total_images": len(records) if args.pcb_roi else None,
        "pcb_roi_valid_anomaly_images": len(roi_valid_anomaly_rows) if args.pcb_roi else None,
        "pcb_roi_invalid_anomaly_detections": roi_invalid_anomaly_count if args.pcb_roi else None,
        "pcb_roi_default_postprocessor_pixel_f1": roi_default_f1 if args.pcb_roi else None,
        "pcb_roi_default_tp": roi_default_tp if args.pcb_roi else None,
        "pcb_roi_default_fp": roi_default_fp if args.pcb_roi else None,
        "pcb_roi_default_fn": roi_default_fn if args.pcb_roi else None,
        "pcb_roi_ground_truth_coverage_micro_valid_anomaly_images": roi_gt_coverage_micro if args.pcb_roi else None,
        "pcb_roi_mean_area_fraction_valid_detections": roi_mean_valid_area if args.pcb_roi else None,
        "pcb_roi_normal_false_positive_pixels_suppressed": roi_normal_fp_suppressed if args.pcb_roi else None,
        "pcb_roi_all_false_positive_pixels_suppressed": roi_all_fp_suppressed if args.pcb_roi else None,
        "pcb_roi_normal_image_false_positive_pixels": roi_normal_fp_total if args.pcb_roi else None,
        "pcb_roi_anomalous_image_false_positive_pixels": roi_anomaly_fp_total if args.pcb_roi else None,
        "pcb_roi_zero_true_positive_anomaly_images": zero_tp_anomaly_filenames if args.pcb_roi else None,
        "pcb_foreground_enabled": bool(args.pcb_foreground),
        "pcb_foreground_detector": (
            "OpenCV GrabCut seeded by image-only blue HSV pixels; constrained to image-derived PCB ROI; "
            "morphological close and conservative dilation; invalid results fall back to rectangular ROI"
        ) if args.pcb_foreground else None,
        "pcb_foreground_parameters": {
            "max_dimension": args.foreground_max_dimension,
            "grabcut_iterations": args.grabcut_iterations,
            "dilation_px": args.foreground_dilation_px,
            "roi_padding_sides_bottom": args.roi_padding,
            "roi_top_padding": args.roi_top_padding,
            "blue_hsv": {
                "hue_min": args.roi_hue_min,
                "hue_max": args.roi_hue_max,
                "min_saturation": args.roi_min_saturation,
                "min_value": args.roi_min_value,
            },
        } if args.pcb_foreground else None,
        "pcb_foreground_valid_masks": foreground_valid_count if args.pcb_foreground else None,
        "pcb_foreground_fallback_masks": foreground_fallback_count if args.pcb_foreground else None,
        "pcb_foreground_fallback_reasons": foreground_fallback_reasons if args.pcb_foreground else None,
        "pcb_foreground_valid_anomaly_images": len(foreground_anomaly_rows) if args.pcb_foreground else None,
        "pcb_foreground_invalid_anomaly_images": foreground_invalid_anomaly_count if args.pcb_foreground else None,
        "pcb_foreground_mean_area_fraction_all_images": foreground_mean_area if args.pcb_foreground else None,
        "pcb_foreground_mean_area_fraction_valid_masks": foreground_mean_valid_area if args.pcb_foreground else None,
        "pcb_foreground_ground_truth_coverage_micro_valid_anomalies": (
            foreground_gt_coverage_micro if args.pcb_foreground else None
        ),
        "pcb_foreground_default_pixel_f1": foreground_f1 if args.pcb_foreground else None,
        "pcb_foreground_default_tp": foreground_tp if args.pcb_foreground else None,
        "pcb_foreground_default_fp": foreground_fp if args.pcb_foreground else None,
        "pcb_foreground_default_fn": foreground_fn if args.pcb_foreground else None,
        "pcb_foreground_normal_image_fp": foreground_normal_fp if args.pcb_foreground else None,
        "pcb_foreground_anomalous_image_fp": foreground_anomaly_fp if args.pcb_foreground else None,
        "pcb_foreground_normal_fp_suppressed_vs_roi": (
            foreground_normal_fp_suppressed if args.pcb_foreground else None
        ),
        "pcb_foreground_zero_tp_anomaly_images": (
            foreground_zero_tp_anomalies if args.pcb_foreground else None
        ),
        "score_separation_fields": [
            "gt_score_mean", "gt_score_median", "gt_score_p90", "gt_score_p95",
            "gt_score_p99", "gt_score_max", "non_gt_roi_score_p95",
            "non_gt_roi_score_p99", "gt_fraction_above_non_gt_p95",
            "gt_fraction_above_non_gt_p99"
        ],
        "threshold_sweep_validation_only": sweep,
        "threshold_sweep_interpolation": "bilinear resize of continuous anomaly scores to native image/mask resolution before thresholding",
        "threshold_sweep_quantiles": [float(value) for value in quantiles],
        "heatmap_shared_score_range": {"low_q01": heatmap_range[0], "high_q995": heatmap_range[1]},
        "heatmap_normalization": "shared 1st-to-99.5th percentile score scale over all validation maps",
        "best_threshold_on_validation_only": max(sweep, key=lambda item: item["pixel_f1"]) if sweep else None,
        "best_roi_threshold_on_validation_only": max(sweep, key=lambda item: item.get("roi_pixel_f1", -1.0)) if args.pcb_roi and sweep else None,
        "best_foreground_threshold_on_validation_only": (
            max(sweep, key=lambda item: item.get("foreground_pixel_f1", -1.0))
            if args.pcb_foreground and sweep else None
        ),
        "foreground_expansions_on_validation_only": foreground_expansion_summary or None,
        "normal_only_threshold_calibration_on_validation_only": (
            normal_calibration_report["summary"] if normal_calibration_report else None
        ),
        "warning": "Threshold sweeps, foreground expansion evaluation, and normal-only cross-validation are validation diagnostics only. They are not independent test performance and must not be deployed without a separate frozen calibration/held-out evaluation.",
    }
    with (output / "threshold_diagnostics.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)

    # Stratified contact sheet: normal and anomalous samples, if present.
    rng = random.Random(args.seed)
    normal_rows = [row for row in records if row["label"] == "normal"]
    anomaly_rows = [row for row in records if row["label"] == "anomaly"]
    chosen = (
        rng.sample(normal_rows, min(args.samples_per_class, len(normal_rows)))
        + rng.sample(anomaly_rows, min(args.samples_per_class, len(anomaly_rows)))
    )
    chosen.sort(key=lambda row: (row["label"], row["filename"]))
    cols = 2
    tile_w, tile_h = 760, 250
    panel_w, panel_h = 175, 175
    sheet = Image.new("RGB", (cols * tile_w, max(1, (len(chosen) + cols - 1) // cols) * tile_h), "#0a1d2a")
    draw = ImageDraw.Draw(sheet)
    title_font = get_font(16)
    caption_font = get_font(11)

    for index, row in enumerate(chosen):
        col, grid_row = index % cols, index // cols
        x0, y0 = col * tile_w, grid_row * tile_h
        draw.rectangle((x0 + 4, y0 + 4, x0 + tile_w - 4, y0 + tile_h - 4), fill="#112d3d", outline="#355568", width=2)
        draw.text((x0 + 12, y0 + 8), "{} · {}".format(row["label"].upper(), row["filename"]), fill="#e6f0f5", font=title_font)
        raw_heat = heatmap_overlay(row["original"], row["anomaly_map_native"], heatmap_range)
        gt_overlay = mask_overlay(row["original"], row["truth"], (245, 190, 35))
        pred_overlay = mask_overlay(row["original"], row["default_mask"], (235, 55, 65))
        panels = [
            (row["original"], "ORIGINAL", x0 + 12),
            (gt_overlay, "GROUND TRUTH", x0 + 198),
            (raw_heat, "RAW ANOMALY MAP", x0 + 384),
            (pred_overlay, "DEFAULT PRED MASK", x0 + 570),
        ]
        for image, caption, px in panels:
            fitted = fit_image(image, panel_w, panel_h)
            sheet.paste(fitted, (px, y0 + 34))
            draw.rectangle((px, y0 + 34, px + fitted.width, y0 + 34 + fitted.height), outline="#7a93a1", width=1)
            draw.text((px, y0 + 214), caption, fill="#d6e2e9", font=caption_font)
        draw.text(
            (x0 + 12, y0 + 232),
            "score={:.4f}  GT px={}  default pred px={}  default F1={:.3f}".format(
                row["image_score"], row["gt_pixels"], row["default_pred_pixels"], row["default_pixel_f1"]
            ),
            fill="#9bb0bd",
            font=caption_font,
        )

    contact_path = output / "validation_anomaly_maps.jpg"
    sheet.save(contact_path, quality=92)

    # Add a deterministic, error-focused contact sheet so the most informative
    # false alarms and missed anomalies are reviewed instead of random samples.
    worst_normal = sorted(
        normal_rows, key=lambda row: row["default_fp"], reverse=True
    )[:args.samples_per_class]
    worst_anomaly = sorted(
        anomaly_rows, key=lambda row: row["default_fn"], reverse=True
    )[:args.samples_per_class]
    error_cases = (
        [("NORMAL · HIGHEST FALSE POSITIVE", row) for row in worst_normal]
        + [("ANOMALY · MOST MISSED PIXELS", row) for row in worst_anomaly]
    )
    error_cols = 2
    error_tile_w, error_tile_h = 760, 250
    error_panel_w, error_panel_h = 175, 175
    error_sheet = Image.new(
        "RGB",
        (error_cols * error_tile_w, max(1, (len(error_cases) + error_cols - 1) // error_cols) * error_tile_h),
        "#0a1d2a",
    )
    error_draw = ImageDraw.Draw(error_sheet)

    for index, (case_label, row) in enumerate(error_cases):
        col, grid_row = index % error_cols, index // error_cols
        x0, y0 = col * error_tile_w, grid_row * error_tile_h
        error_draw.rectangle(
            (x0 + 4, y0 + 4, x0 + error_tile_w - 4, y0 + error_tile_h - 4),
            fill="#112d3d", outline="#355568", width=2
        )
        error_draw.text(
            (x0 + 12, y0 + 8),
            "{} · {}".format(case_label, row["filename"]),
            fill="#e6f0f5", font=title_font
        )
        raw_heat = heatmap_overlay(row["original"], row["anomaly_map_native"], heatmap_range)
        gt_overlay = mask_overlay(row["original"], row["truth"], (245, 190, 35))
        pred_overlay = mask_overlay(row["original"], row["default_mask"], (235, 55, 65))
        panels = [
            (row["original"], "ORIGINAL", x0 + 12),
            (gt_overlay, "GROUND TRUTH", x0 + 198),
            (raw_heat, "RAW ANOMALY MAP", x0 + 384),
            (pred_overlay, "DEFAULT PRED MASK", x0 + 570),
        ]
        for image, caption, px in panels:
            fitted = fit_image(image, error_panel_w, error_panel_h)
            error_sheet.paste(fitted, (px, y0 + 34))
            error_draw.rectangle(
                (px, y0 + 34, px + fitted.width, y0 + 34 + fitted.height),
                outline="#7a93a1", width=1
            )
            error_draw.text(
                (px, y0 + 214), caption, fill="#d6e2e9", font=caption_font
            )
        error_draw.text(
            (x0 + 12, y0 + 232),
            "score={:.4f}  GT={}  pred={}  TP={} FP={} FN={}".format(
                row["image_score"], row["gt_pixels"], row["default_pred_pixels"],
                row["default_tp"], row["default_fp"], row["default_fn"]
            ),
            fill="#9bb0bd", font=caption_font
        )

    error_contact_path = output / "error_case_anomaly_maps.jpg"
    error_sheet.save(error_contact_path, quality=92)

    # A higher-resolution 2x2 gallery of the two worst normal false alarms
    # and two most-missed anomalous samples for careful manual review.
    focus_cases = (
        [("NORMAL · TOP FALSE POSITIVE", row) for row in worst_normal[:2]]
        + [("ANOMALY · MOST MISSED PIXELS", row) for row in worst_anomaly[:2]]
    )
    focus_cols = 2
    focus_tile_w = 1808 if args.pcb_foreground else (1300 if args.pcb_roi else 1040)
    focus_tile_h = 340
    focus_panel_w, focus_panel_h = 240, 240
    focus_sheet = Image.new(
        "RGB",
        (focus_cols * focus_tile_w, max(1, (len(focus_cases) + focus_cols - 1) // focus_cols) * focus_tile_h),
        "#0a1d2a",
    )
    focus_draw = ImageDraw.Draw(focus_sheet)

    for index, (case_label, row) in enumerate(focus_cases):
        col, grid_row = index % focus_cols, index // focus_cols
        x0, y0 = col * focus_tile_w, grid_row * focus_tile_h
        focus_draw.rectangle(
            (x0 + 4, y0 + 4, x0 + focus_tile_w - 4, y0 + focus_tile_h - 4),
            fill="#112d3d", outline="#355568", width=2
        )
        focus_draw.text(
            (x0 + 12, y0 + 8),
            "{} · {}".format(case_label, row["filename"]),
            fill="#e6f0f5", font=title_font
        )
        raw_heat = heatmap_overlay(row["original"], row["anomaly_map_native"], heatmap_range)
        gt_overlay = mask_overlay(row["original"], row["truth"], (245, 190, 35))
        pred_overlay = mask_overlay(row["original"], row["default_mask"], (235, 55, 65))
        panels = [
            (draw_roi_outline(row["original"], row["roi_bbox"]) if args.pcb_roi else row["original"], "ORIGINAL + ROI" if args.pcb_roi else "ORIGINAL", x0 + 12),
            (gt_overlay, "GROUND TRUTH", x0 + 266),
            (raw_heat, "RAW ANOMALY MAP", x0 + 520),
            (pred_overlay, "DEFAULT PRED MASK", x0 + 774),
        ]
        if args.pcb_roi:
            roi_overlay = mask_overlay(row["original"], row["roi_default_mask"], (30, 210, 140))
            panels.append((roi_overlay, "ROI-FILTERED PRED", x0 + 1028))
        if args.pcb_foreground:
            foreground_overlay = mask_overlay(
                row["original"], row["foreground_mask"], (65, 155, 255)
            )
            foreground_prediction_overlay = mask_overlay(
                row["original"], row["foreground_default_mask"], (235, 70, 75)
            )
            panels.append((foreground_overlay, "FOREGROUND MASK", x0 + 1282))
            panels.append((
                foreground_prediction_overlay, "FOREGROUND-FILTERED PRED", x0 + 1536
            ))
        for image, caption, px in panels:
            fitted = fit_image(image, focus_panel_w, focus_panel_h)
            focus_sheet.paste(fitted, (px, y0 + 34))
            focus_draw.rectangle(
                (px, y0 + 34, px + fitted.width, y0 + 34 + fitted.height),
                outline="#7a93a1", width=1
            )
            focus_draw.text(
                (px, y0 + 280), caption, fill="#d6e2e9", font=caption_font
            )
        focus_draw.text(
            (x0 + 12, y0 + 306),
            "score={:.4f}  GT={}  pred={}  TP={} FP={} FN={}".format(
                row["image_score"], row["gt_pixels"], row["default_pred_pixels"],
                row["default_tp"], row["default_fp"], row["default_fn"]
            ),
            fill="#9bb0bd", font=caption_font
        )

    focus_contact_path = output / "focus_case_anomaly_maps.jpg"
    focus_sheet.save(focus_contact_path, quality=94)

    foreground_contact_path = None
    if args.pcb_foreground:
        foreground_cases = (
            [("NORMAL · FOREGROUND MASK", row) for row in worst_normal[:6]]
            + [("ANOMALY · FOREGROUND MASK", row) for row in worst_anomaly]
        )
        contact_cols = 2
        contact_tile_w, contact_tile_h = 1120, 300
        contact_panel_w, contact_panel_h = 250, 210
        foreground_sheet = Image.new(
            "RGB",
            (contact_cols * contact_tile_w,
             max(1, (len(foreground_cases) + contact_cols - 1) // contact_cols) * contact_tile_h),
            "#0a1d2a",
        )
        foreground_draw = ImageDraw.Draw(foreground_sheet)
        for index, (case_label, row) in enumerate(foreground_cases):
            col, grid_row = index % contact_cols, index // contact_cols
            x0, y0 = col * contact_tile_w, grid_row * contact_tile_h
            foreground_draw.rectangle(
                (x0 + 4, y0 + 4, x0 + contact_tile_w - 4, y0 + contact_tile_h - 4),
                fill="#112d3d", outline="#355568", width=2
            )
            foreground_draw.text(
                (x0 + 12, y0 + 8),
                "{} · {}".format(case_label, row["filename"]),
                fill="#e6f0f5", font=title_font
            )
            panels = [
                (draw_roi_outline(row["original"], row["roi_bbox"]), "ORIGINAL + ROI"),
                (mask_overlay(row["original"], row["foreground_mask"], (65, 155, 255)), "FOREGROUND MASK"),
                (mask_overlay(row["original"], row["truth"], (245, 190, 35)), "GROUND TRUTH"),
                (heatmap_overlay(row["original"], row["anomaly_map_native"], heatmap_range), "RAW ANOMALY MAP"),
            ]
            for panel_index, (panel_image, caption) in enumerate(panels):
                px = x0 + 12 + panel_index * 272
                fitted = fit_image(panel_image, contact_panel_w, contact_panel_h)
                foreground_sheet.paste(fitted, (px, y0 + 34))
                foreground_draw.rectangle(
                    (px, y0 + 34, px + fitted.width, y0 + 34 + fitted.height),
                    outline="#7a93a1", width=1
                )
                foreground_draw.text(
                    (px, y0 + 252), caption, fill="#d6e2e9", font=caption_font
                )
            foreground_draw.text(
                (x0 + 12, y0 + 275),
                "FG valid={} fallback={} area={:.3f} TP={} FP={} FN={} coverage={}".format(
                    row["foreground_valid"], row["foreground_fallback"],
                    row["foreground_area_fraction"], row["default_foreground_tp"],
                    row["default_foreground_fp"], row["default_foreground_fn"],
                    "{:.2%}".format(row["gt_foreground_coverage"])
                    if row["gt_foreground_coverage"] != "" else "n/a"
                ),
                fill="#9bb0bd", font=caption_font
            )
        foreground_contact_path = output / "pcb_foreground_audit_contact_sheet.jpg"
        foreground_sheet.save(foreground_contact_path, quality=93)

    print("\nPATCHCORE VALIDATION DIAGNOSTICS")
    print("Category:", args.category)
    print("Images:", len(records))
    print("Anomaly images:", summary["anomaly_images"])
    print("Normal images:", summary["normal_images"])
    print("Default post-processor micro pixel F1:", "{:.6f}".format(default_f1))
    print("Default TP / FP / FN:", default_tp, "/", default_fp, "/", default_fn)
    if args.pcb_roi:
        print("PCB ROI valid detections:", roi_valid_count, "/", len(records))
        print("PCB ROI default pixel F1:", "{:.6f}".format(roi_default_f1))
        print("PCB ROI default TP / FP / FN:", roi_default_tp, "/", roi_default_fp, "/", roi_default_fn)
        print("PCB ROI valid anomalous images:", len(roi_valid_anomaly_rows), "/", len(roi_anomaly_rows))
        print("PCB ROI invalid anomalous detections:", roi_invalid_anomaly_count)
        print("PCB ROI ground-truth coverage on valid anomalous images:", roi_gt_coverage_micro)
        print("PCB ROI mean area fraction among valid detections:", roi_mean_valid_area)
        print("PCB ROI normal false-positive pixels suppressed:", roi_normal_fp_suppressed)
    if args.pcb_foreground:
        print("PCB foreground valid masks:", foreground_valid_count, "/", len(records))
        print("PCB foreground safety fallbacks:", foreground_fallback_count)
        print("PCB foreground fallback reasons:", foreground_fallback_reasons)
        print("PCB foreground mean area fraction (all images):", foreground_mean_area)
        print("PCB foreground mean area fraction (valid masks):", foreground_mean_valid_area)
        print("PCB foreground valid anomalous images:", len(foreground_anomaly_rows), "/", len(anomaly_rows))
        print("PCB foreground invalid anomalous images:", foreground_invalid_anomaly_count)
        print("PCB foreground ground-truth coverage on valid anomalies:", foreground_gt_coverage_micro)
        print("PCB foreground default pixel F1:", "{:.6f}".format(foreground_f1))
        print("PCB foreground default TP / FP / FN:", foreground_tp, "/", foreground_fp, "/", foreground_fn)
        print("PCB foreground normal false-positive pixels:", foreground_normal_fp)
        print("PCB foreground normal FP suppressed vs ROI:", foreground_normal_fp_suppressed)
        print("PCB foreground masks:", output / "foreground_masks")
    if normal_calibration_report:
        print("\nNORMAL-ONLY CROSS-VALIDATED THRESHOLD CALIBRATION (VALIDATION ONLY)")
        for row in normal_calibration_report["summary"]:
            print(
                "path={path} target_normal_FPR={target:.3%} threshold={threshold:.6f} "
                "heldout_normal_FPR={normal_fpr:.3%} normal_image_alarm={normal_alarm:.1%} "
                "anomaly_P/R/F1={precision:.3%}/{recall:.3%}/{f1:.4f} "
                "combined_P/R/F1={combined_precision:.3%}/{combined_recall:.3%}/{combined_f1:.4f} "
                "worst_anomaly_recall={worst:.3%}".format(
                    path=row["path"],
                    target=row["target_normal_pixel_fpr"],
                    threshold=row["threshold_from_normal_only_mean"],
                    normal_fpr=row["held_out_normal_pixel_fpr_within_mask_mean"],
                    normal_alarm=row["held_out_normal_image_false_alarm_rate_mean"],
                    precision=row["anomaly_pixel_precision_mean"],
                    recall=row["anomaly_pixel_recall_micro_mean"],
                    f1=row["anomaly_pixel_f1_micro_mean"],
                    combined_precision=row["combined_pixel_precision_mean"],
                    combined_recall=row["combined_pixel_recall_mean"],
                    combined_f1=row["combined_pixel_f1_mean"],
                    worst=row["anomaly_pixel_recall_min_mean"],
                )
            )
        print("Normal-only calibration reports:", output / "normal_only_threshold_calibration")
    if foreground_expansion_summary:
        print("\nFOREGROUND EXPANSION × PATCHCORE DEFAULT-PREDICTION AUDIT (VALIDATION ONLY)")
        for row in foreground_expansion_summary:
            print(
                "extra={extra}px effective~{effective}px F1={f1:.6f} "
                "P={precision:.6f} R={recall:.6f} TP/FP/FN={tp}/{fp}/{fn} "
                "normal_FP={normal_fp} normal_FP_suppressed={suppressed} "
                "GT_coverage={coverage:.2%} min_GT_coverage={min_coverage:.2%} "
                "normal_FG/ROI={normal_fg:.2%}".format(
                    extra=row["additional_expansion_px"],
                    effective=row["effective_nominal_expansion_px"],
                    f1=row["prediction_pixel_f1"],
                    precision=row["prediction_precision"],
                    recall=row["prediction_recall"],
                    tp=row["prediction_tp"],
                    fp=row["prediction_fp"],
                    fn=row["prediction_fn"],
                    normal_fp=row["normal_prediction_fp"],
                    suppressed=row["normal_fp_suppressed_vs_roi"],
                    coverage=row["anomaly_gt_foreground_coverage_micro"] or 0.0,
                    min_coverage=row["anomaly_gt_foreground_coverage_min"] or 0.0,
                    normal_fg=row["normal_mean_foreground_fraction_of_roi"] or 0.0,
                )
            )
        print("Expansion prediction audit:", output / "foreground_expansion_prediction_audit")
    print("Shared heatmap score range (q01 to q995):", heatmap_range)
    print("Threshold sweep: bilinear native-resolution scores, 50 quantiles")
    print("\nVALIDATION-ONLY RAW MAP THRESHOLD SWEEP")
    for row in sweep:
        print(
            "threshold={:.8f} pixel_f1={:.6f} precision={:.6f} recall={:.6f}".format(
                row["threshold"], row["pixel_f1"], row["precision"], row["recall"]
            )
        )
    print("\nContact sheet:", contact_path)
    print("Error-focused contact sheet:", error_contact_path)
    print("High-resolution focus cases:", focus_contact_path)
    if foreground_contact_path is not None:
        print("PCB foreground audit contact sheet:", foreground_contact_path)
    print("Threshold report:", output / "threshold_diagnostics.json")
    print("Per-image report:", output / "per_image.csv")
    print("Threshold sweep uses validation labels and is diagnostic only.")
    print("Held-out test split was not read.")


if __name__ == "__main__":
    main()
