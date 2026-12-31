#!/usr/bin/env python3
"""Validation-only sweep of saved PCB foreground masks with conservative expansion.

The saved foreground mask is generated from the image only. This tool expands
that saved mask by fixed native-resolution square structuring elements, clips
it to the independently image-derived asymmetric PCB ROI, and only then reads
validation annotations to score coverage. It does not run PatchCore, retrain,
or read the held-out test split.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError("Validation image folder not found: {}".format(directory))
    files = [
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(files, key=lambda path: path.name.lower())


def load_binary(path: Path, target_size: tuple[int, int]) -> tuple[np.ndarray, dict[str, Any]]:
    with Image.open(path) as source:
        source_size = tuple(source.size)
        image = source.convert("L")
        resized = source_size != target_size
        if resized:
            image = image.resize(target_size, Image.Resampling.NEAREST)
        mask = np.asarray(image, dtype=np.uint8) > 0

    src_ratio = source_size[0] / float(max(source_size[1], 1))
    target_ratio = target_size[0] / float(max(target_size[1], 1))
    ratio_delta = abs(src_ratio - target_ratio) / max(target_ratio, 1e-12)
    return mask, {
        "source_width": int(source_size[0]),
        "source_height": int(source_size[1]),
        "mask_resized": bool(resized),
        "aspect_ratio_relative_difference": float(ratio_delta),
        "aspect_ratio_warning": bool(ratio_delta > 0.01),
    }


def detect_asymmetric_blue_roi(
    image: Image.Image,
    *,
    side_bottom_padding: float = 0.08,
    top_padding: float = 0.40,
    hue_min: int = 125,
    hue_max: int = 195,
    min_saturation: int = 55,
    min_value: int = 35,
) -> tuple[np.ndarray, tuple[int, int, int, int] | None, bool, float]:
    """Recreate the current image-only PCB2 asymmetric blue ROI."""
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
    bbox = closed.getbbox()
    if bbox is None:
        return np.ones((height, width), dtype=bool), None, False, blue_fraction

    left, top, right, bottom = bbox
    box_width, box_height = right - left, bottom - top
    if box_width <= 0 or box_height <= 0:
        return np.ones((height, width), dtype=bool), bbox, False, blue_fraction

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
        return np.ones((height, width), dtype=bool), bbox, False, blue_fraction

    roi = np.zeros((height, width), dtype=bool)
    roi[y0:y1, x0:x1] = True
    return roi, bbox, True, blue_fraction


def expand_mask(mask: np.ndarray, radius_px: int, roi: np.ndarray) -> np.ndarray:
    """Expand with an OpenCV elliptical kernel, then constrain the result to ROI."""
    if mask.shape != roi.shape:
        raise ValueError("foreground mask and ROI must have identical shapes")
    if radius_px < 0:
        raise ValueError("expansion radius cannot be negative")
    if radius_px == 0:
        return np.logical_and(mask, roi)

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required for native-resolution expansion. "
            "Install opencv-python-headless or run inside the PatchCore environment."
        ) from exc

    kernel_size = radius_px * 2 + 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    expanded = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
    return np.logical_and(expanded > 0, roi)


def overlay_mask(
    image: Image.Image,
    mask: np.ndarray,
    color: tuple[int, int, int],
    alpha: float = 0.50,
) -> Image.Image:
    base = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    tint = np.asarray(color, dtype=np.float32)
    base[mask] = base[mask] * (1.0 - alpha) + tint * alpha
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")


def coverage_overlay(
    image: Image.Image, truth: np.ndarray, foreground: np.ndarray
) -> Image.Image:
    base = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
    retained = truth & foreground
    excluded = truth & ~foreground
    base[retained] = base[retained] * 0.42 + np.asarray((35, 225, 135)) * 0.58
    base[excluded] = base[excluded] * 0.15 + np.asarray((255, 55, 65)) * 0.85
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")


def load_font(size: int, bold: bool = False):
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_anomaly_contact_sheet(
    records: list[dict[str, Any]],
    expansion_px: int,
    output_path: Path,
) -> None:
    selected = [row for row in records if row["label"] == "anomaly"]
    columns = 2
    tile_width, tile_height = 1120, 330
    panel_width, panel_height = 250, 210
    rows = (len(selected) + columns - 1) // columns
    canvas = Image.new(
        "RGB",
        (columns * tile_width, max(1, rows) * tile_height),
        "#071522",
    )
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(18, bold=True)
    caption_font = load_font(13)

    for index, row in enumerate(selected):
        col, row_index = index % columns, index // columns
        x0, y0 = col * tile_width, row_index * tile_height
        draw.rectangle(
            (x0 + 4, y0 + 4, x0 + tile_width - 4, y0 + tile_height - 4),
            fill="#102a3a",
            outline="#38576a",
            width=2,
        )
        coverage = row["expansion_metrics"][str(expansion_px)]["gt_coverage"]
        draw.text(
            (x0 + 12, y0 + 8),
            "{} · {} · EXPANSION {} PX · COVERAGE {}".format(
                row["label"].upper(), row["filename"], expansion_px,
                "n/a" if coverage is None else "{:.2%}".format(coverage),
            ),
            fill="#f0f6fb",
            font=title_font,
        )
        panels = [
            (row["original"], "ORIGINAL"),
            (overlay_mask(row["original"], row["truth"], (245, 190, 35)), "GROUND TRUTH"),
            (overlay_mask(
                row["original"], row["base_foreground"], (55, 155, 245)
            ), "SAVED FOREGROUND"),
            (coverage_overlay(
                row["original"], row["truth"],
                row["expanded_masks"][expansion_px],
            ), "GREEN=RETAINED · RED=EXCLUDED"),
        ]
        for panel_index, (panel, caption) in enumerate(panels):
            px = x0 + 12 + panel_index * 272
            fitted = panel.convert("RGB")
            scale = min(panel_width / fitted.width, panel_height / fitted.height)
            fitted = fitted.resize(
                (
                    max(1, int(round(fitted.width * scale))),
                    max(1, int(round(fitted.height * scale))),
                ),
                Image.Resampling.LANCZOS,
            )
            canvas.paste(fitted, (px, y0 + 38))
            draw.rectangle(
                (px, y0 + 38, px + fitted.width, y0 + 38 + fitted.height),
                outline="#7a93a1",
                width=1,
            )
            draw.text((px, y0 + 254), caption, fill="#d6e2e9", font=caption_font)
        draw.text(
            (x0 + 12, y0 + 282),
            "GT={} retained={} excluded={} FG/ROI={:.2%} ROI-valid={}".format(
                row["gt_pixels"],
                row["expansion_metrics"][str(expansion_px)]["gt_retained_pixels"],
                row["expansion_metrics"][str(expansion_px)]["gt_excluded_pixels"],
                row["expansion_metrics"][str(expansion_px)]["foreground_fraction_of_roi"],
                row["roi_valid"],
            ),
            fill="#9bb0bd",
            font=caption_font,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=93)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sweep native-resolution expansion of saved PCB2 foreground masks across validation images."
    )
    parser.add_argument("--dataset", default="api/datasets/forgeguard-patchcore-data")
    parser.add_argument("--category", default="pcb2")
    parser.add_argument(
        "--foreground-run",
        default="runs/forgeguard-patchcore/pcb2/diagnostics-foreground",
        help="Diagnostics output directory containing foreground_masks/ from the base 7px run.",
    )
    parser.add_argument(
        "--expansions",
        nargs="+",
        type=int,
        default=[0, 7, 14, 21, 28, 42, 56, 84],
        help="Additional native-resolution elliptical dilation radii applied to the saved base mask.",
    )
    parser.add_argument("--expected-images", type=int, default=99)
    parser.add_argument(
        "--output",
        default="runs/forgeguard-patchcore/pcb2/foreground-expansion-audit",
    )
    args = parser.parse_args()

    if args.category.lower() != "pcb2":
        parser.error("This experimental sweep is restricted to category pcb2.")
    if args.expected_images < 1:
        parser.error("--expected-images must be positive.")
    if not args.expansions or any(value < 0 or value > 160 for value in args.expansions):
        parser.error("--expansions must contain integers between 0 and 160.")
    expansions = sorted(set(args.expansions))
    if expansions[0] != 0:
        parser.error("Include expansion 0 to retain the saved foreground baseline.")

    dataset_root = Path(args.dataset).expanduser().resolve()
    category_root = dataset_root / args.category
    foreground_directory = Path(args.foreground_run).expanduser().resolve() / "foreground_masks"
    output_directory = Path(args.output).expanduser().resolve()

    normal_images = image_files(category_root / "val" / "good")
    anomaly_images = image_files(category_root / "val" / "bad")
    images = [(path, "normal") for path in normal_images] + [
        (path, "anomaly") for path in anomaly_images
    ]
    images.sort(key=lambda item: item[0].name.lower())
    if len(images) != args.expected_images:
        raise RuntimeError(
            "Expected {} validation images, found {} (normal={}, anomaly={}). "
            "Check the dataset path; no partial audit was written.".format(
                args.expected_images, len(images), len(normal_images), len(anomaly_images)
            )
        )
    if not anomaly_images:
        raise RuntimeError("No anomalous validation images were found.")

    records: list[dict[str, Any]] = []
    for image_path, label in images:
        mask_path = foreground_directory / "{}_foreground.png".format(image_path.stem)
        if not mask_path.is_file():
            raise FileNotFoundError("Saved foreground mask missing: {}".format(mask_path))
        truth_path = category_root / "val" / "ground_truth" / "{}.png".format(image_path.stem)

        with Image.open(image_path) as source:
            original = source.convert("RGB")
        size = original.size
        base_foreground, foreground_geometry = load_binary(mask_path, size)

        if label == "anomaly":
            if not truth_path.is_file():
                raise FileNotFoundError("Ground-truth mask missing: {}".format(truth_path))
            truth, truth_geometry = load_binary(truth_path, size)
        else:
            truth = np.zeros((original.height, original.width), dtype=bool)
            truth_geometry = {
                "source_width": original.width,
                "source_height": original.height,
                "mask_resized": False,
                "aspect_ratio_relative_difference": 0.0,
                "aspect_ratio_warning": False,
            }

        roi, roi_bbox, roi_valid, blue_fraction = detect_asymmetric_blue_roi(original)
        base_foreground = base_foreground & roi
        gt_pixels = int(truth.sum())
        roi_pixels = int(roi.sum())
        roi_gt_pixels = int((truth & roi).sum())
        expanded_masks: dict[int, np.ndarray] = {}
        expansion_metrics: dict[str, dict[str, Any]] = {}

        for radius in expansions:
            expanded = expand_mask(base_foreground, radius, roi)
            expanded_masks[radius] = expanded
            retained = int((truth & expanded).sum())
            excluded = gt_pixels - retained
            foreground_pixels = int(expanded.sum())
            expansion_metrics[str(radius)] = {
                "expansion_px": radius,
                "gt_pixels": gt_pixels,
                "gt_retained_pixels": retained,
                "gt_excluded_pixels": excluded,
                "gt_coverage": float(retained / gt_pixels) if gt_pixels else None,
                "foreground_pixels": foreground_pixels,
                "foreground_area_fraction": float(expanded.mean()),
                "foreground_fraction_of_roi": (
                    float(foreground_pixels / roi_pixels) if roi_pixels else 1.0
                ),
                "roi_pixels": roi_pixels,
                "roi_gt_pixels": roi_gt_pixels,
                "roi_gt_coverage": float(roi_gt_pixels / gt_pixels) if gt_pixels else None,
                "roi_area_fraction": float(roi.mean()),
                "roi_background_pixels_excluded": int(roi_pixels - foreground_pixels),
            }

        records.append({
            "filename": image_path.name,
            "label": label,
            "image_width": original.width,
            "image_height": original.height,
            "gt_pixels": gt_pixels,
            "roi_valid": bool(roi_valid),
            "roi_bbox": list(roi_bbox) if roi_bbox else None,
            "blue_pixel_fraction": blue_fraction,
            "roi_area_fraction": float(roi.mean()),
            "roi_gt_pixels": roi_gt_pixels,
            "roi_gt_coverage": float(roi_gt_pixels / gt_pixels) if gt_pixels else None,
            "foreground_mask_resized": foreground_geometry["mask_resized"],
            "foreground_aspect_ratio_warning": foreground_geometry["aspect_ratio_warning"],
            "ground_truth_mask_resized": truth_geometry["mask_resized"],
            "ground_truth_aspect_ratio_warning": truth_geometry["aspect_ratio_warning"],
            "base_foreground": base_foreground,
            "expanded_masks": expanded_masks,
            "expansion_metrics": expansion_metrics,
            "original": original,
            "truth": truth,
        })

    summary_rows: list[dict[str, Any]] = []
    per_image_rows: list[dict[str, Any]] = []
    anomaly_rows = [row for row in records if row["label"] == "anomaly"]
    normal_rows = [row for row in records if row["label"] == "normal"]

    for radius in expansions:
        anomaly_gt_total = sum(row["gt_pixels"] for row in anomaly_rows)
        anomaly_retained_total = sum(
            row["expansion_metrics"][str(radius)]["gt_retained_pixels"]
            for row in anomaly_rows
        )
        per_anomaly_coverage = [
            row["expansion_metrics"][str(radius)]["gt_coverage"]
            for row in anomaly_rows
        ]
        finite_coverage = [value for value in per_anomaly_coverage if value is not None]
        normal_fg_roi_fraction = [
            row["expansion_metrics"][str(radius)]["foreground_fraction_of_roi"]
            for row in normal_rows
        ]
        all_fg_area_fraction = [
            row["expansion_metrics"][str(radius)]["foreground_area_fraction"]
            for row in records
        ]
        worst_anomaly = min(
            anomaly_rows,
            key=lambda row: (
                row["expansion_metrics"][str(radius)]["gt_coverage"]
                if row["expansion_metrics"][str(radius)]["gt_coverage"] is not None
                else 1.0
            ),
        )
        summary_rows.append({
            "extra_expansion_px": radius,
            "effective_expansion_including_saved_7px": 7 + radius,
            "images": len(records),
            "normal_images": len(normal_rows),
            "anomaly_images": len(anomaly_rows),
            "anomaly_gt_pixels": anomaly_gt_total,
            "anomaly_gt_retained_pixels": anomaly_retained_total,
            "anomaly_gt_excluded_pixels": anomaly_gt_total - anomaly_retained_total,
            "anomaly_gt_coverage_micro": (
                float(anomaly_retained_total / anomaly_gt_total) if anomaly_gt_total else None
            ),
            "anomaly_coverage_min": min(finite_coverage) if finite_coverage else None,
            "anomaly_coverage_mean": (
                float(statistics.mean(finite_coverage)) if finite_coverage else None
            ),
            "anomaly_images_below_99pct_coverage": sum(
                value < 0.99 for value in finite_coverage
            ),
            "worst_anomaly_filename": worst_anomaly["filename"],
            "worst_anomaly_coverage": worst_anomaly["expansion_metrics"][str(radius)]["gt_coverage"],
            "normal_mean_foreground_fraction_of_roi": (
                float(statistics.mean(normal_fg_roi_fraction)) if normal_fg_roi_fraction else None
            ),
            "normal_median_foreground_fraction_of_roi": (
                float(statistics.median(normal_fg_roi_fraction)) if normal_fg_roi_fraction else None
            ),
            "all_images_mean_foreground_area_fraction": (
                float(statistics.mean(all_fg_area_fraction)) if all_fg_area_fraction else None
            ),
        })

        for row in records:
            metric = row["expansion_metrics"][str(radius)]
            per_image_rows.append({
                "filename": row["filename"],
                "label": row["label"],
                "expansion_px": radius,
                "effective_expansion_including_saved_7px": 7 + radius,
                "image_width": row["image_width"],
                "image_height": row["image_height"],
                "gt_pixels": metric["gt_pixels"],
                "roi_valid": row["roi_valid"],
                "roi_bbox": json.dumps(row["roi_bbox"]),
                "roi_area_fraction": metric["roi_area_fraction"],
                "roi_gt_pixels": metric["roi_gt_pixels"],
                "roi_gt_coverage": metric["roi_gt_coverage"],
                "foreground_mask_resized": row["foreground_mask_resized"],
                "ground_truth_mask_resized": row["ground_truth_mask_resized"],
                "foreground_pixels": metric["foreground_pixels"],
                "foreground_area_fraction": metric["foreground_area_fraction"],
                "foreground_fraction_of_roi": metric["foreground_fraction_of_roi"],
                "gt_retained_pixels": metric["gt_retained_pixels"],
                "gt_excluded_pixels": metric["gt_excluded_pixels"],
                "gt_coverage": metric["gt_coverage"],
                "roi_background_pixels_excluded": metric["roi_background_pixels_excluded"],
            })

    output_directory.mkdir(parents=True, exist_ok=True)
    summary = {
        "category": args.category,
        "split": "val",
        "foreground_source": str(foreground_directory),
        "images": len(records),
        "normal_images": len(normal_rows),
        "anomaly_images": len(anomaly_rows),
        "base_mask_description": (
            "Saved image-only GrabCut mask from the 7px run. Additional expansion is a "
            "native-resolution elliptical dilation and is clipped to the independent image-only "
            "8% sides/bottom, 40% top asymmetric ROI."
        ),
        "ground_truth_policy": (
            "Validation masks are read only after image-only ROI reconstruction and foreground "
            "expansion; they are used only for evaluation metrics. This tool does not read test."
        ),
        "expansion_sweep": summary_rows,
        "warnings": [
            "This is a validation-only morphology sensitivity study, not an approved deployment mask.",
            "Foreground expansion changes both defect coverage and background retained inside the ROI.",
            "A high pixel coverage alone is insufficient; review normal foreground fractions and all anomaly cases.",
            "Mask dimension resizes are recorded and should be investigated before deployment.",
        ],
    }
    with (output_directory / "foreground_expansion_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)

    if per_image_rows:
        with (output_directory / "foreground_expansion_per_image.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(per_image_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_image_rows)

    with (output_directory / "foreground_expansion_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    contact_radius = max(expansions)
    render_anomaly_contact_sheet(
        records,
        contact_radius,
        output_directory / "foreground_expansion_anomaly_contact_sheet.jpg",
    )

    print("PCB2 foreground expansion audit")
    print("Validation images:", len(records), "(normal={}, anomaly={})".format(len(normal_rows), len(anomaly_rows)))
    print("Source foreground masks:", foreground_directory)
    print("Additional elliptical expansions:", expansions)
    print("\nEXPANSION SUMMARY (validation only)")
    for row in summary_rows:
        print(
            "extra={extra}px effective~{effective}px coverage={coverage:.2%} "
            "min_case={minimum:.2%} worst={worst} normal_FG/ROI={normal:.2%} "
            "mean_FG_area={area:.2%}".format(
                extra=row["extra_expansion_px"],
                effective=row["effective_expansion_including_saved_7px"],
                coverage=row["anomaly_gt_coverage_micro"] or 0.0,
                minimum=row["anomaly_coverage_min"] or 0.0,
                worst=row["worst_anomaly_filename"],
                normal=row["normal_mean_foreground_fraction_of_roi"] or 0.0,
                area=row["all_images_mean_foreground_area_fraction"] or 0.0,
            )
        )
    print("\nSummary JSON:", output_directory / "foreground_expansion_summary.json")
    print("Summary CSV:", output_directory / "foreground_expansion_summary.csv")
    print("Per-image CSV:", output_directory / "foreground_expansion_per_image.csv")
    print("Anomaly contact sheet:", output_directory / "foreground_expansion_anomaly_contact_sheet.jpg")
    print("Held-out test split: NOT USED")
    print("No PatchCore checkpoint was loaded and no model was trained.")


if __name__ == "__main__":
    main()
