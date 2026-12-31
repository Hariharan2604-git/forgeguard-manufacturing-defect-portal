#!/usr/bin/env python3
"""Inspect one PCB validation image's ground-truth mask against ROI padding.

This utility does not run PatchCore and does not use the ground-truth mask to
construct the ROI. The ROI is estimated only from the original image's HSV
blue-pixel mask; the ground-truth mask is used afterward to audit coverage.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def detect_blue_pcb_roi(
    image: Image.Image,
    padding_fraction: float,
    hue_min: int,
    hue_max: int,
    min_saturation: int,
    min_value: int,
    top_padding_fraction: float | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int] | None, tuple[int, int, int, int] | None, float, bool]:
    """Return image-only ROI mask, raw blue bbox, padded bbox, blue fraction and validity.

    When top_padding_fraction is supplied, it replaces only the top margin.
    Horizontal and bottom margins continue to use padding_fraction.
    """
    if not 0.0 <= padding_fraction <= 0.5:
        raise ValueError("padding must be between 0 and 0.5")
    if top_padding_fraction is not None and not 0.0 <= top_padding_fraction <= 0.8:
        raise ValueError("top padding must be between 0 and 0.8")

    hsv = np.asarray(image.convert("HSV"), dtype=np.uint8)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    blue = (
        (hue >= hue_min)
        & (hue <= hue_max)
        & (saturation >= min_saturation)
        & (value >= min_value)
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
    valid = (
        0.05 <= area_fraction <= 0.85
        and 1.0 <= aspect_ratio <= 4.5
        and blue_fraction >= 0.005
    )
    if not valid:
        return np.ones((height, width), dtype=bool), raw_bbox, None, blue_fraction, False

    mask = np.zeros((height, width), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask, raw_bbox, (x0, y0, x1, y1), blue_fraction, True


def load_font(size: int, bold: bool = False):
    candidates = (
        ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf"]
        if bold else
        ["/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"]
    )
    for candidate in candidates:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def render_audit(
    image: Image.Image,
    truth: np.ndarray,
    paddings: list[float],
    settings: dict[str, int],
    output_path: Path,
    top_extensions: list[float] | None = None,
) -> list[dict[str, object]]:
    width, height = image.size
    experiments = (
        [(paddings[0], top_extension) for top_extension in top_extensions]
        if top_extensions is not None
        else [(padding, None) for padding in paddings]
    )
    total_gt = int(truth.sum())
    header_font = load_font(22, bold=True)
    body_font = load_font(17)
    small_font = load_font(14)

    tile_w = 900
    image_w = 850
    image_h = int(round(height * image_w / width))
    tile_h = image_h + 145
    cols = 2
    rows = (len(experiments) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile_w, rows * tile_h), "#071522")
    draw = ImageDraw.Draw(canvas)

    results: list[dict[str, object]] = []
    for index, (padding, top_extension) in enumerate(experiments):
        roi, raw_bbox, padded_bbox, blue_fraction, valid = detect_blue_pcb_roi(
            image,
            padding_fraction=padding,
            hue_min=settings["hue_min"],
            hue_max=settings["hue_max"],
            min_saturation=settings["min_saturation"],
            min_value=settings["min_value"],
            top_padding_fraction=top_extension,
        )

        inside = int(np.logical_and(truth, roi).sum())
        outside = int(np.logical_and(truth, ~roi).sum())
        coverage = inside / float(total_gt) if total_gt else 1.0
        area_fraction = float(roi.mean())

        results.append({
            "padding": padding,
            "top_extension": top_extension,
            "valid": valid,
            "raw_blue_bbox": raw_bbox,
            "roi_bbox": padded_bbox,
            "blue_pixel_fraction": blue_fraction,
            "roi_area_fraction": area_fraction,
            "gt_pixels": total_gt,
            "gt_inside_roi_pixels": inside,
            "gt_outside_roi_pixels": outside,
            "gt_roi_coverage": coverage,
        })

        col, row = index % cols, index // cols
        x0, y0 = col * tile_w, row * tile_h
        draw.rectangle(
            (x0 + 5, y0 + 5, x0 + tile_w - 5, y0 + tile_h - 5),
            fill="#102a3a", outline="#38576a", width=2
        )
        draw.text(
            (x0 + 22, y0 + 14),
            (
                f"ROI TOP EXTENSION {top_extension:.0%} (SIDES/BOTTOM {padding:.0%})  |  "
                f"{'VALID' if valid else 'INVALID / FULL-FRAME FALLBACK'}"
                if top_extension is not None
                else f"ROI PADDING {padding:.0%}  |  {'VALID' if valid else 'INVALID / FULL-FRAME FALLBACK'}"
            ),
            fill="#f0f6fb", font=header_font
        )

        # Green = annotated defect pixels retained inside ROI.
        # Red = annotated defect pixels excluded by ROI.
        base = np.asarray(image.convert("RGB"), dtype=np.float32)
        color = base.copy()
        inside_gt = np.logical_and(truth, roi)
        outside_gt = np.logical_and(truth, ~roi)

        green = np.array([35, 225, 135], dtype=np.float32)
        red = np.array([255, 65, 70], dtype=np.float32)
        alpha_inside = 0.50
        alpha_outside = 0.80
        color[inside_gt] = (
            color[inside_gt] * (1 - alpha_inside) + green * alpha_inside
        )
        color[outside_gt] = (
            color[outside_gt] * (1 - alpha_outside) + red * alpha_outside
        )
        overlay = Image.fromarray(np.clip(color, 0, 255).astype(np.uint8), mode="RGB")
        overlay = overlay.resize((image_w, image_h), Image.Resampling.LANCZOS)
        canvas.paste(overlay, (x0 + 22, y0 + 52))

        scale_x = image_w / float(width)
        scale_y = image_h / float(height)
        roi_draw = ImageDraw.Draw(canvas)
        if raw_bbox is not None:
            rx0, ry0, rx1, ry1 = raw_bbox
            roi_draw.rectangle(
                (
                    x0 + 22 + int(rx0 * scale_x),
                    y0 + 52 + int(ry0 * scale_y),
                    x0 + 22 + int(rx1 * scale_x),
                    y0 + 52 + int(ry1 * scale_y),
                ),
                outline="#f6c453",
                width=2,
            )
        if padded_bbox is not None:
            px0, py0, px1, py1 = padded_bbox
            roi_draw.rectangle(
                (
                    x0 + 22 + int(px0 * scale_x),
                    y0 + 52 + int(py0 * scale_y),
                    x0 + 22 + int(px1 * scale_x),
                    y0 + 52 + int(py1 * scale_y),
                ),
                outline="#20e19b",
                width=4,
            )

        stats_y = y0 + 60 + image_h
        draw.text(
            (x0 + 22, stats_y),
            f"GT pixels: {total_gt:,}   Inside: {inside:,}   Outside: {outside:,}",
            fill="#edf3f7", font=body_font
        )
        draw.text(
            (x0 + 22, stats_y + 28),
            (
                f"Coverage: {coverage:.2%}   ROI area: {area_fraction:.2%}   Blue pixels: {blue_fraction:.2%}"
            ),
            fill="#b7c9d5", font=body_font
        )
        draw.text(
            (x0 + 22, stats_y + 55),
            f"Raw blue bbox: {raw_bbox}   Padded ROI: {padded_bbox}",
            fill="#8fa9b8", font=small_font
        )

    draw.text(
        (20, canvas.height - 24),
        "Legend: GREEN = GT defect pixels inside ROI | RED = GT defect pixels outside ROI | "
        "YELLOW = raw blue bbox | BRIGHT GREEN = padded ROI",
        fill="#d8e6ef",
        font=small_font,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=94)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit one PCB image's ground-truth defect coverage across ROI paddings."
    )
    parser.add_argument("--dataset", default="api/datasets/forgeguard-patchcore-data")
    parser.add_argument("--category", default="pcb2")
    parser.add_argument("--filename", default="pcb2_009078.jpg")
    parser.add_argument("--paddings", nargs="+", type=float, default=[0.08, 0.12, 0.16, 0.20])
    parser.add_argument(
        "--top-extensions",
        nargs="+",
        type=float,
        help="Optional asymmetric top-margin sweep, relative to raw blue-bbox height. "
             "Uses the first --paddings value for both sides and bottom.",
    )
    parser.add_argument("--hue-min", type=int, default=125)
    parser.add_argument("--hue-max", type=int, default=195)
    parser.add_argument("--min-saturation", type=int, default=55)
    parser.add_argument("--min-value", type=int, default=35)
    parser.add_argument(
        "--output",
        default="runs/forgeguard-patchcore/pcb2/roi-audit/pcb2_009078_roi_audit.jpg",
    )
    args = parser.parse_args()

    if not args.paddings or any(p < 0 or p > 0.5 for p in args.paddings):
        parser.error("paddings must contain values between 0 and 0.5")
    if args.top_extensions is not None and (
        not args.top_extensions or any(p < 0 or p > 0.8 for p in args.top_extensions)
    ):
        parser.error("top-extensions must contain values between 0 and 0.8")

    category_root = Path(args.dataset).expanduser().resolve() / args.category
    image_path = category_root / "val" / "bad" / args.filename
    mask_path = category_root / "val" / "ground_truth" / (Path(args.filename).stem + ".png")

    if not image_path.is_file():
        raise FileNotFoundError(f"Validation anomaly image not found: {image_path}")
    if not mask_path.is_file():
        raise FileNotFoundError(f"Ground-truth mask not found: {mask_path}")

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    with Image.open(mask_path) as source:
        truth = np.asarray(source.convert("L").resize(image.size, Image.Resampling.NEAREST)) > 0

    settings = {
        "hue_min": args.hue_min,
        "hue_max": args.hue_max,
        "min_saturation": args.min_saturation,
        "min_value": args.min_value,
    }
    output = Path(args.output).expanduser().resolve()
    results = render_audit(
        image, truth, args.paddings, settings, output,
        top_extensions=args.top_extensions,
    )

    print("PCB ROI boundary audit")
    print("Image:", image_path)
    print("Mask:", mask_path)
    print("Output:", output)
    print("GT defect pixels:", int(truth.sum()))
    for row in results:
        print(
            "padding={:.0%} top_extension={} valid={} coverage={:.4%} inside={} outside={} "
            "roi_area={:.4%} raw_bbox={} roi_bbox={}".format(
                row["padding"],
                "uniform" if row["top_extension"] is None else "{:.0%}".format(row["top_extension"]),
                row["valid"], row["gt_roi_coverage"],
                row["gt_inside_roi_pixels"], row["gt_outside_roi_pixels"],
                row["roi_area_fraction"], row["raw_blue_bbox"], row["roi_bbox"]
            )
        )


if __name__ == "__main__":
    main()
