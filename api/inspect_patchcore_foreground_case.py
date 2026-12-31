#!/usr/bin/env python3
"""Audit one PCB validation annotation against saved foreground masks.

This utility is read-only with respect to source images, annotations, model
checkpoints, and live inference. Ground truth is used only after image-derived
foreground masks have already been generated. The official test split is not
supported by this tool.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter


DEFAULT_RUNS = {
    "7": "runs/forgeguard-patchcore/pcb2/diagnostics-foreground",
    "15": "runs/forgeguard-patchcore/pcb2/diagnostics-foreground-d15",
    "21": "runs/forgeguard-patchcore/pcb2/diagnostics-foreground-d21",
    "28": "runs/forgeguard-patchcore/pcb2/diagnostics-foreground-d28",
}


def parse_foreground_run(value: str) -> tuple[str, Path]:
    """Parse DILATION=RUN_DIRECTORY."""
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            "foreground runs must use DILATION=RUN_DIRECTORY, e.g. 7=runs/.../diagnostics-foreground"
        )
    label, directory = value.split("=", 1)
    label = label.strip()
    directory = directory.strip()
    if not label or not directory:
        raise argparse.ArgumentTypeError("foreground run label and directory cannot be empty")
    return label, Path(directory).expanduser()


def load_binary_mask(path: Path, target_size: tuple[int, int]) -> tuple[np.ndarray, dict[str, Any]]:
    """Load a mask, nearest-neighbor resize if required, and report source geometry."""
    with Image.open(path) as source:
        original_size = tuple(source.size)
        mask_image = source.convert("L")
        resized = original_size != target_size
        if resized:
            mask_image = mask_image.resize(target_size, Image.Resampling.NEAREST)
        mask = np.asarray(mask_image, dtype=np.uint8) > 0

    source_ratio = original_size[0] / float(max(original_size[1], 1))
    target_ratio = target_size[0] / float(max(target_size[1], 1))
    ratio_delta = abs(source_ratio - target_ratio) / max(target_ratio, 1e-12)
    return mask, {
        "source_size": list(original_size),
        "target_size": list(target_size),
        "size_match": not resized,
        "resized_to_image": resized,
        "aspect_ratio_relative_difference": float(ratio_delta),
        "aspect_ratio_warning": bool(ratio_delta > 0.01),
    }


def bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return an exclusive xyxy bounding box, or None for an empty mask."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def centroid_from_mask(mask: np.ndarray) -> tuple[float, float] | None:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def detect_asymmetric_blue_roi(
    image: Image.Image,
    *,
    side_bottom_padding: float = 0.08,
    top_padding: float = 0.40,
    hue_min: int = 125,
    hue_max: int = 195,
    min_saturation: int = 55,
    min_value: int = 35,
) -> tuple[np.ndarray, tuple[int, int, int, int] | None, tuple[int, int, int, int] | None, float, bool]:
    """Recreate the image-only blue-board ROI used by the PatchCore diagnostic."""
    hsv = np.asarray(image.convert("HSV"), dtype=np.uint8)
    blue = (
        (hsv[:, :, 0] >= hue_min)
        & (hsv[:, :, 0] <= hue_max)
        & (hsv[:, :, 1] >= min_saturation)
        & (hsv[:, :, 2] >= min_value)
    )
    height, width = blue.shape
    blue_fraction = float(blue.mean())
    binary = Image.fromarray(blue.astype(np.uint8) * 255, mode="L")
    closed = binary.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.MinFilter(9))
    raw_bbox = closed.getbbox()
    if raw_bbox is None:
        return np.ones((height, width), dtype=bool), None, None, blue_fraction, False

    left, top, right, bottom = raw_bbox
    box_width, box_height = right - left, bottom - top
    if box_width <= 0 or box_height <= 0:
        return np.ones((height, width), dtype=bool), raw_bbox, None, blue_fraction, False

    pad_x = max(3, int(round(box_width * side_bottom_padding)))
    pad_bottom = max(3, int(round(box_height * side_bottom_padding)))
    pad_top = max(3, int(round(box_height * top_padding)))
    x0 = max(0, left - pad_x)
    y0 = max(0, top - pad_top)
    x1 = min(width, right + pad_x)
    y1 = min(height, bottom + pad_bottom)
    roi_width, roi_height = x1 - x0, y1 - y0
    area_fraction = roi_width * roi_height / float(width * height)
    aspect_ratio = roi_width / float(max(roi_height, 1))
    valid = (
        0.05 <= area_fraction <= 0.85
        and 1.0 <= aspect_ratio <= 4.5
        and blue_fraction >= 0.005
    )
    if not valid:
        return np.ones((height, width), dtype=bool), raw_bbox, None, blue_fraction, False
    roi = np.zeros((height, width), dtype=bool)
    roi[y0:y1, x0:x1] = True
    return roi, raw_bbox, (x0, y0, x1, y1), blue_fraction, True


def bbox_area(box: tuple[int, int, int, int] | None) -> int:
    if box is None:
        return 0
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def bbox_iou(
    first: tuple[int, int, int, int] | None,
    second: tuple[int, int, int, int] | None,
) -> float:
    if first is None or second is None:
        return 0.0
    x0, y0 = max(first[0], second[0]), max(first[1], second[1])
    x1, y1 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, x1 - x0) * max(0, y1 - y0)
    union = bbox_area(first) + bbox_area(second) - intersection
    return float(intersection / union) if union else 0.0


def bbox_gap(
    first: tuple[int, int, int, int] | None,
    second: tuple[int, int, int, int] | None,
) -> float | None:
    """Minimum Euclidean gap between two axis-aligned boxes (0 when touching/overlap)."""
    if first is None or second is None:
        return None
    dx = max(first[0] - second[2], second[0] - first[2], 0)
    dy = max(first[1] - second[3], second[1] - first[3], 0)
    return float(math.hypot(dx, dy))


def mean_excluded_gt_distance(
    foreground: np.ndarray,
    excluded_gt: np.ndarray,
) -> tuple[float | None, float | None]:
    """Distance of GT pixels outside foreground to nearest included foreground pixel."""
    if not excluded_gt.any():
        return 0.0, 0.0
    if not foreground.any():
        return None, None
    try:
        import cv2

        distance = cv2.distanceTransform(
            (~foreground).astype(np.uint8), cv2.DIST_L2, 3
        )
        values = distance[excluded_gt]
        return float(values.mean()), float(values.max())
    except ImportError:
        # Avoid a mandatory OpenCV dependency for this audit utility.
        try:
            from scipy.ndimage import distance_transform_edt

            distance = distance_transform_edt(~foreground)
            values = distance[excluded_gt]
            return float(values.mean()), float(values.max())
        except ImportError:
            return None, None


def compare_masks(
    truth: np.ndarray,
    foreground: np.ndarray,
    geometry: dict[str, Any],
    label: str,
) -> dict[str, Any]:
    if truth.shape != foreground.shape:
        raise ValueError(
            "Mask shape mismatch after loading: truth={} foreground={}".format(
                truth.shape, foreground.shape
            )
        )

    gt_pixels = int(truth.sum())
    foreground_pixels = int(foreground.sum())
    intersection = int(np.logical_and(truth, foreground).sum())
    outside = int(np.logical_and(truth, ~foreground).sum())
    union = int(np.logical_or(truth, foreground).sum())
    excluded = np.logical_and(truth, ~foreground)

    gt_bbox = bbox_from_mask(truth)
    foreground_bbox = bbox_from_mask(foreground)
    raw_blue_bbox = geometry.get("raw_blue_bbox_xyxy")
    roi_bbox = geometry.get("asymmetric_roi_bbox_xyxy")
    gt_inside_raw_blue_bbox = 0
    gt_inside_roi = 0
    if raw_blue_bbox is not None:
        raw_box_mask = np.zeros_like(truth, dtype=bool)
        raw_box_mask[raw_blue_bbox[1]:raw_blue_bbox[3], raw_blue_bbox[0]:raw_blue_bbox[2]] = True
        gt_inside_raw_blue_bbox = int(np.logical_and(truth, raw_box_mask).sum())
    if roi_bbox is not None:
        roi_box_mask = np.zeros_like(truth, dtype=bool)
        roi_box_mask[roi_bbox[1]:roi_bbox[3], roi_bbox[0]:roi_bbox[2]] = True
        gt_inside_roi = int(np.logical_and(truth, roi_box_mask).sum())
    gt_centroid = centroid_from_mask(truth)
    foreground_centroid = centroid_from_mask(foreground)
    centroid_distance = (
        float(math.dist(gt_centroid, foreground_centroid))
        if gt_centroid is not None and foreground_centroid is not None
        else None
    )
    mean_distance, max_distance = mean_excluded_gt_distance(foreground, excluded)

    height, width = truth.shape
    return {
        "dilation": label,
        "image_width": int(width),
        "image_height": int(height),
        **geometry,
        "gt_pixels": gt_pixels,
        "foreground_pixels": foreground_pixels,
        "gt_inside_foreground_pixels": intersection,
        "gt_outside_foreground_pixels": outside,
        "gt_foreground_coverage": float(intersection / gt_pixels) if gt_pixels else None,
        "foreground_precision_vs_gt": float(intersection / foreground_pixels) if foreground_pixels else None,
        "mask_iou": float(intersection / union) if union else 0.0,
        "gt_bbox_xyxy": list(gt_bbox) if gt_bbox else None,
        "foreground_bbox_xyxy": list(foreground_bbox) if foreground_bbox else None,
        "gt_inside_raw_blue_bbox_pixels": gt_inside_raw_blue_bbox,
        "gt_outside_raw_blue_bbox_pixels": gt_pixels - gt_inside_raw_blue_bbox,
        "gt_raw_blue_bbox_coverage": float(gt_inside_raw_blue_bbox / gt_pixels) if gt_pixels else None,
        "gt_inside_asymmetric_roi_pixels": gt_inside_roi,
        "gt_outside_asymmetric_roi_pixels": gt_pixels - gt_inside_roi,
        "gt_asymmetric_roi_coverage": float(gt_inside_roi / gt_pixels) if gt_pixels else None,
        "gt_bbox_top_extension_beyond_raw_blue_px": (
            max(0, raw_blue_bbox[1] - gt_bbox[1])
            if raw_blue_bbox is not None and gt_bbox is not None else None
        ),
        "gt_bbox_left_extension_beyond_raw_blue_px": (
            max(0, raw_blue_bbox[0] - gt_bbox[0])
            if raw_blue_bbox is not None and gt_bbox is not None else None
        ),
        "gt_bbox_right_extension_beyond_raw_blue_px": (
            max(0, gt_bbox[2] - raw_blue_bbox[2])
            if raw_blue_bbox is not None and gt_bbox is not None else None
        ),
        "gt_bbox_bottom_extension_beyond_raw_blue_px": (
            max(0, gt_bbox[3] - raw_blue_bbox[3])
            if raw_blue_bbox is not None and gt_bbox is not None else None
        ),
        "raw_blue_bbox_xyxy": list(raw_blue_bbox) if raw_blue_bbox else None,
        "asymmetric_roi_bbox_xyxy": list(roi_bbox) if roi_bbox else None,
        "gt_bbox_area": bbox_area(gt_bbox),
        "foreground_bbox_area": bbox_area(foreground_bbox),
        "bbox_iou": bbox_iou(gt_bbox, foreground_bbox),
        "bbox_gap_pixels": bbox_gap(gt_bbox, foreground_bbox),
        "gt_centroid_xy": list(gt_centroid) if gt_centroid else None,
        "foreground_centroid_xy": list(foreground_centroid) if foreground_centroid else None,
        "centroid_distance_pixels": centroid_distance,
        "excluded_gt_mean_distance_to_foreground": mean_distance,
        "excluded_gt_max_distance_to_foreground": max_distance,
        "empty_gt_mask": gt_pixels == 0,
        "empty_foreground_mask": foreground_pixels == 0,
    }


def load_font(size: int, bold: bool = False):
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/Library/Fonts/Arial Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def overlay_mask(
    image: Image.Image,
    mask: np.ndarray,
    color: tuple[int, int, int],
    alpha: float = 0.52,
) -> Image.Image:
    base = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    tint = np.asarray(color, dtype=np.float32)
    base[mask] = base[mask] * (1.0 - alpha) + tint * alpha
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")


def overlay_gt_coverage(
    image: Image.Image,
    truth: np.ndarray,
    foreground: np.ndarray,
) -> Image.Image:
    """Green is GT retained by foreground; red is GT clipped by foreground."""
    base = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    retained = np.logical_and(truth, foreground)
    excluded = np.logical_and(truth, ~foreground)
    base[retained] = base[retained] * 0.45 + np.asarray((35, 225, 135)) * 0.55
    base[excluded] = base[excluded] * 0.18 + np.asarray((255, 55, 65)) * 0.82
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")


def draw_image_geometry(
    image: Image.Image,
    raw_blue_bbox: tuple[int, int, int, int] | None,
    roi_bbox: tuple[int, int, int, int] | None,
) -> Image.Image:
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    width = max(2, output.width // 500)
    if raw_blue_bbox is not None:
        draw.rectangle(raw_blue_bbox, outline=(255, 190, 35), width=width)
    if roi_bbox is not None:
        draw.rectangle(roi_bbox, outline=(35, 225, 135), width=width + 1)
    return output


def draw_bboxes(
    image: Image.Image,
    truth_bbox: tuple[int, int, int, int] | None,
    foreground_bbox: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    output = image.convert("RGB").copy()
    draw = ImageDraw.Draw(output)
    scale = max(2, output.width // 500)
    if foreground_bbox is not None:
        draw.rectangle(foreground_bbox, outline=(50, 175, 255), width=scale)
    if truth_bbox is not None:
        draw.rectangle(truth_bbox, outline=(255, 190, 35), width=scale)
    return output


def render_contact_sheet(
    image: Image.Image,
    truth: np.ndarray,
    foregrounds: dict[str, np.ndarray],
    metrics: list[dict[str, Any]],
    output_path: Path,
) -> None:
    raw_box = metrics[0].get("raw_blue_bbox_xyxy") if metrics else None
    roi_box = metrics[0].get("asymmetric_roi_bbox_xyxy") if metrics else None
    panels: list[tuple[Image.Image, str]] = [
        (draw_image_geometry(image, raw_box, roi_box), "ORIGINAL: RAW BLUE BBOX + PADDED ROI"),
        (overlay_mask(image, truth, (255, 190, 35)), "GROUND TRUTH (YELLOW)"),
    ]
    for label, mask in foregrounds.items():
        panels.append((overlay_mask(image, mask, (55, 155, 245)), "FOREGROUND {} PX".format(label)))

    by_label = {row["dilation"]: row for row in metrics}
    for label in ("7", "28"):
        if label in foregrounds:
            row = by_label[label]
            panels.append((
                overlay_gt_coverage(image, truth, foregrounds[label]),
                "GT VS FG {} PX: COVERAGE {:.2%}".format(
                    label, row["gt_foreground_coverage"] or 0.0
                ),
            ))

    columns = 4
    panel_width, panel_height = 480, 330
    header_height = 48
    rows = (len(panels) + columns - 1) // columns
    canvas = Image.new(
        "RGB",
        (columns * panel_width, rows * (panel_height + header_height) + 92),
        "#071522",
    )
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(20, bold=True)
    caption_font = load_font(15)

    for index, (panel, caption) in enumerate(panels):
        col, row_index = index % columns, index // columns
        x0 = col * panel_width
        y0 = row_index * (panel_height + header_height)
        draw.rectangle(
            (x0 + 3, y0 + 3, x0 + panel_width - 3, y0 + panel_height + header_height - 3),
            fill="#102a3a",
            outline="#38576a",
            width=2,
        )
        fitted = panel.convert("RGB")
        scale = min((panel_width - 24) / fitted.width, (panel_height - 18) / fitted.height)
        fitted = fitted.resize(
            (
                max(1, int(round(fitted.width * scale))),
                max(1, int(round(fitted.height * scale))),
            ),
            Image.Resampling.LANCZOS,
        )
        draw.text((x0 + 12, y0 + 8), caption, fill="#f0f6fb", font=title_font)
        px = x0 + (panel_width - fitted.width) // 2
        py = y0 + header_height + (panel_height - fitted.height) // 2
        canvas.paste(fitted, (px, py))
        draw.rectangle(
            (px, py, px + fitted.width - 1, py + fitted.height - 1),
            outline="#8ba4b2",
            width=1,
        )

    # A compact metrics legend is placed after the panels.
    footer_y = rows * (panel_height + header_height)
    footer = Image.new("RGB", (canvas.width, 92), "#071522")
    footer_draw = ImageDraw.Draw(footer)
    footer_draw.text(
        (14, 10),
        "Legend: BLUE = foreground mask | YELLOW = ground-truth annotation | "
        "GREEN = GT retained | RED = GT excluded",
        fill="#d8e6ef",
        font=caption_font,
    )
    summary_parts = []
    for row in metrics:
        coverage = row["gt_foreground_coverage"]
        summary_parts.append(
            "{}px coverage={} outside={} mask-IoU={:.4f}".format(
                row["dilation"],
                "n/a" if coverage is None else "{:.2%}".format(coverage),
                row["gt_outside_foreground_pixels"],
                row["mask_iou"],
            )
        )
    footer_draw.text(
        (14, 44), "   |   ".join(summary_parts), fill="#9fb8c7", font=caption_font
    )
    canvas.paste(footer, (0, footer_y))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=94)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit PCB2_009078 ground-truth geometry against saved foreground masks."
    )
    parser.add_argument("--dataset", default="api/datasets/forgeguard-patchcore-data")
    parser.add_argument("--category", default="pcb2")
    parser.add_argument("--filename", default="pcb2_009078.jpg")
    parser.add_argument(
        "--foreground-run",
        action="append",
        type=parse_foreground_run,
        dest="foreground_runs",
        help="DILATION=RUN_DIRECTORY. Repeat to compare multiple saved runs.",
    )
    parser.add_argument(
        "--output",
        default=(
            "runs/forgeguard-patchcore/pcb2/foreground-boundary-audit/"
            "pcb2_009078_boundary_audit.jpg"
        ),
    )
    args = parser.parse_args()

    if args.category.lower() != "pcb2":
        parser.error("This focused boundary audit is currently restricted to category pcb2.")
    if Path(args.filename).name != args.filename:
        parser.error("--filename must be a filename, not a path.")

    dataset_root = Path(args.dataset).expanduser().resolve()
    category_root = dataset_root / args.category
    image_path = category_root / "val" / "bad" / args.filename
    truth_path = category_root / "val" / "ground_truth" / (Path(args.filename).stem + ".png")

    if not image_path.is_file():
        raise FileNotFoundError("Validation anomaly image not found: {}".format(image_path))
    if not truth_path.is_file():
        raise FileNotFoundError("Validation ground-truth mask not found: {}".format(truth_path))

    selected_runs = args.foreground_runs or [
        (label, Path(directory)) for label, directory in DEFAULT_RUNS.items()
    ]
    labels = [label for label, _ in selected_runs]
    if len(labels) != len(set(labels)):
        parser.error("Foreground run dilation labels must be unique.")

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    target_size = image.size
    truth, truth_geometry = load_binary_mask(truth_path, target_size)
    roi_mask, raw_blue_bbox, roi_bbox, blue_fraction, roi_valid = detect_asymmetric_blue_roi(image)
    roi_geometry = {
        "raw_blue_bbox_xyxy": list(raw_blue_bbox) if raw_blue_bbox else None,
        "asymmetric_roi_bbox_xyxy": list(roi_bbox) if roi_bbox else None,
        "asymmetric_roi_valid": bool(roi_valid),
        "blue_pixel_fraction": float(blue_fraction),
        "asymmetric_roi_area_fraction": float(roi_mask.mean()),
    }
    roi_gt_inside = int(np.logical_and(truth, roi_mask).sum())
    roi_gt_coverage = roi_gt_inside / float(truth.sum()) if truth.any() else None

    foregrounds: dict[str, np.ndarray] = {}
    metrics: list[dict[str, Any]] = []
    for label, run_directory in selected_runs:
        mask_path = run_directory / "foreground_masks" / (
            Path(args.filename).stem + "_foreground.png"
        )
        if not mask_path.is_file():
            raise FileNotFoundError(
                "Foreground mask for dilation {} not found: {}".format(label, mask_path)
            )
        foreground, geometry = load_binary_mask(mask_path, target_size)
        foregrounds[label] = foreground
        metrics.append(compare_masks(
            truth, foreground, {**geometry, **roi_geometry}, label
        ))

    output_path = Path(args.output).expanduser().resolve()
    json_path = output_path.with_suffix(".json")
    csv_path = output_path.with_suffix(".csv")
    render_contact_sheet(image, truth, foregrounds, metrics, output_path)

    summary = {
        "category": args.category,
        "split": "val",
        "filename": args.filename,
        "image_path": str(image_path),
        "ground_truth_path": str(truth_path),
        "image_size": list(target_size),
        "ground_truth_geometry": truth_geometry,
        "ground_truth_pixels": int(truth.sum()),
        "ground_truth_bbox_xyxy": (
            list(bbox_from_mask(truth)) if bbox_from_mask(truth) else None
        ),
        "image_derived_roi": {
            **roi_geometry,
            "gt_inside_roi_pixels": roi_gt_inside,
            "gt_outside_roi_pixels": int(truth.sum()) - roi_gt_inside,
            "gt_coverage": roi_gt_coverage,
        },
        "foreground_runs": metrics,
        "interpretation_note": (
            "Ground truth is used only for post-hoc coverage/alignment diagnostics. "
            "Foreground masks are loaded from existing image-only runs. Any automatic "
            "nearest-neighbor resize is reported and is not proof of exact registration."
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    if metrics:
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(metrics[0].keys()))
            writer.writeheader()
            for row in metrics:
                writer.writerow({
                    key: json.dumps(value) if isinstance(value, (list, dict)) else value
                    for key, value in row.items()
                })

    print("PCB foreground boundary audit")
    print("Image:", image_path)
    print("Ground truth:", truth_path)
    print("Image size (W,H):", target_size)
    print("Ground-truth native size (W,H):", truth_geometry["source_size"])
    print("Ground-truth resized to image:", truth_geometry["resized_to_image"])
    print("Ground-truth aspect-ratio warning:", truth_geometry["aspect_ratio_warning"])
    print("Ground-truth pixels:", int(truth.sum()))
    print("Ground-truth bbox xyxy:", bbox_from_mask(truth))
    print("Raw blue bbox xyxy:", raw_blue_bbox)
    print("Asymmetric ROI bbox xyxy:", roi_bbox)
    print("Asymmetric ROI valid:", roi_valid)
    print("Ground-truth coverage inside asymmetric ROI:", roi_gt_coverage)
    for row in metrics:
        print(
            "dilation={dilation}px coverage={coverage:.2%} outside={outside} "
            "raw_blue_coverage={raw_coverage:.2%} roi_coverage={roi_coverage:.2%} "
            "bbox_iou={bbox_iou:.5f} bbox_gap={bbox_gap} excluded_gt_mean_distance={distance} "
            "fg_pixels={fg} fg_size_match={size_match}".format(
                dilation=row["dilation"],
                coverage=row["gt_foreground_coverage"] or 0.0,
                outside=row["gt_outside_foreground_pixels"],
                raw_coverage=row["gt_raw_blue_bbox_coverage"] or 0.0,
                roi_coverage=row["gt_asymmetric_roi_coverage"] or 0.0,
                bbox_iou=row["bbox_iou"],
                bbox_gap=row["bbox_gap_pixels"],
                distance=row["excluded_gt_mean_distance_to_foreground"],
                fg=row["foreground_pixels"],
                size_match=row["size_match"],
            )
        )
        if row["aspect_ratio_warning"]:
            print("  WARNING: foreground mask aspect ratio differs from source image by >1%.")
        if row["resized_to_image"]:
            print("  WARNING: foreground mask was nearest-neighbor resized; verify registration.")
    print("Contact sheet:", output_path)
    print("JSON report:", json_path)
    print("CSV report:", csv_path)
    print("No checkpoint was loaded; no model was trained; test split was not read.")


if __name__ == "__main__":
    main()
