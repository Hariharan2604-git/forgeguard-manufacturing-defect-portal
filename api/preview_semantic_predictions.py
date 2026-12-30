"""Preview YOLO26 semantic predictions against VisA validation masks.

Samples one anomaly and one normal image per available object category. The
contact sheet shows original, ground-truth overlay, and predicted overlay.
It also prints sampled foreground IoU, precision, recall and predicted defect
pixel counts. It is a diagnostic preview, not a full benchmark evaluation.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO


def font(size: int):
    for candidate in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def resize_fit(image: Image.Image, width: int, height: int) -> Image.Image:
    image = image.convert("RGB")
    scale = min(width / image.width, height / image.height)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def overlay_mask(image: Image.Image, mask: np.ndarray, color: tuple[int, int, int]) -> Image.Image:
    base = np.asarray(image.convert("RGB")).copy()
    if mask.shape != base.shape[:2]:
        mask_image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
        mask = np.asarray(mask_image.resize((base.shape[1], base.shape[0]), Image.Resampling.NEAREST)) > 0
    else:
        mask = mask.astype(bool)

    tint = np.asarray(color, dtype=np.float32)
    base[mask] = np.clip(base[mask].astype(np.float32) * 0.45 + tint * 0.55, 0, 255).astype(np.uint8)
    return Image.fromarray(base, mode="RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare semantic predictions to VisA validation masks.")
    parser.add_argument("--model", required=True, help="Path to a YOLO26 semantic .pt checkpoint.")
    parser.add_argument("--dataset", default="api/datasets/forgeguard-semantic-data")
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="runs/forgeguard-semantic/semantic-prediction-review.jpg")
    args = parser.parse_args()

    root = Path(args.dataset).expanduser().resolve()
    model_path = Path(args.model).expanduser().resolve()
    manifest_path = root / "manifest.csv"
    if not model_path.is_file():
        raise FileNotFoundError("Semantic checkpoint not found: {}".format(model_path))
    if not manifest_path.is_file():
        raise FileNotFoundError("Dataset manifest not found: {}".format(manifest_path))

    by_category: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(
        lambda: {"anomaly": [], "normal": []}
    )
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == args.split and row["label"] in {"anomaly", "normal"}:
                by_category[row["category"]][row["label"]].append(row)

    rng = random.Random(args.seed)
    selected: list[dict[str, str]] = []
    for category in sorted(by_category):
        for label in ("anomaly", "normal"):
            candidates = by_category[category][label]
            if candidates:
                selected.append(rng.choice(candidates))

    if not selected:
        raise RuntimeError("No samples found in the selected manifest split.")

    model = YOLO(str(model_path), task="semantic")
    columns = 3
    tile_width = 570
    tile_height = 230
    panel_width = 170
    panel_height = 160
    header_height = 30
    rows = (len(selected) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), "#081a27")
    draw = ImageDraw.Draw(sheet)
    title_font = font(14)
    panel_font = font(10)
    small_font = font(9)

    total_tp = total_fp = total_fn = 0
    rows_with_zero_prediction = 0

    for index, row in enumerate(selected):
        category = row["category"]
        kind = row["label"]
        filename = row["filename"]
        image_path = root / "images" / args.split / filename
        mask_path = root / "masks" / args.split / (Path(filename).stem + ".png")

        with Image.open(image_path) as source:
            original = source.convert("RGB")
        with Image.open(mask_path) as source_mask:
            ground_truth = np.asarray(source_mask.convert("L")) == 1

        prediction = model.predict(
            source=str(image_path),
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )[0]
        semantic = getattr(prediction, "semantic_mask", None)
        if semantic is None:
            raise RuntimeError("Checkpoint returned no semantic_mask. Check that it is a YOLO26-sem model.")

        predicted = semantic.data
        if hasattr(predicted, "detach"):
            predicted = predicted.detach().cpu().numpy()
        predicted = np.asarray(predicted).squeeze()
        if predicted.ndim != 2:
            raise RuntimeError("Expected a 2D semantic class map; received {}".format(predicted.shape))
        if predicted.shape != ground_truth.shape:
            predicted_image = Image.fromarray(predicted.astype(np.uint8), mode="L")
            predicted = np.asarray(
                predicted_image.resize((ground_truth.shape[1], ground_truth.shape[0]), Image.Resampling.NEAREST)
            )
        predicted = predicted == 1

        tp = int(np.logical_and(predicted, ground_truth).sum())
        fp = int(np.logical_and(predicted, ~ground_truth).sum())
        fn = int(np.logical_and(~predicted, ground_truth).sum())
        total_tp += tp
        total_fp += fp
        total_fn += fn
        predicted_pixels = int(predicted.sum())
        gt_pixels = int(ground_truth.sum())
        if predicted_pixels == 0:
            rows_with_zero_prediction += 1

        left = np.asarray(original)
        gt_overlay = np.asarray(overlay_mask(original, ground_truth, (255, 190, 30)))
        pred_overlay = np.asarray(overlay_mask(original, predicted, (255, 55, 70)))

        col = index % columns
        grid_row = index // columns
        x0 = col * tile_width
        y0 = grid_row * tile_height
        draw.rectangle(
            (x0 + 4, y0 + 4, x0 + tile_width - 4, y0 + tile_height - 4),
            fill="#102a3a",
            outline="#29485a",
            width=2,
        )
        draw.text(
            (x0 + 12, y0 + 8),
            "{} · {}".format(category, kind.upper()),
            fill="#e0edf3",
            font=title_font,
        )

        panels = [
            (left, "ORIGINAL", x0 + 12),
            (gt_overlay, "GROUND TRUTH (YELLOW)", x0 + 198),
            (pred_overlay, "PREDICTION (RED)", x0 + 384),
        ]
        for panel, panel_title, panel_x in panels:
            panel_image = resize_fit(Image.fromarray(panel), panel_width, panel_height)
            panel_y = y0 + header_height
            sheet.paste(panel_image, (panel_x, panel_y))
            draw.rectangle(
                (panel_x, panel_y, panel_x + panel_image.width - 1, panel_y + panel_image.height - 1),
                outline="#6e8797",
                width=1,
            )
            draw.text((panel_x, y0 + tile_height - 25), panel_title, fill="#c5d6df", font=panel_font)

        iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
        draw.text(
            (x0 + 12, y0 + tile_height - 10),
            "GT px {:,} | Pred px {:,} | IoU {:.3f}".format(gt_pixels, predicted_pixels, iou),
            fill="#92aab8",
            font=small_font,
        )
        print(
            "{:<12} {:<8} gt={:>8,} pred={:>8,} tp={:>8,} fp={:>8,} fn={:>8,} IoU={:.4f}".format(
                category, kind, gt_pixels, predicted_pixels, tp, fp, fn, iou
            )
        )

    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    iou = total_tp / (total_tp + total_fp + total_fn) if total_tp + total_fp + total_fn else 1.0
    dice = 2 * total_tp / (2 * total_tp + total_fp + total_fn) if 2 * total_tp + total_fp + total_fn else 0.0

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=93)

    print("\nSAMPLED PIXEL-LEVEL SUMMARY (diagnostic subset, not benchmark)")
    print("Samples:", len(selected))
    print("Samples with zero predicted defect pixels:", rows_with_zero_prediction)
    print("Foreground precision: {:.4f}".format(precision))
    print("Foreground recall:    {:.4f}".format(recall))
    print("Foreground IoU:       {:.4f}".format(iou))
    print("Foreground Dice:      {:.4f}".format(dice))
    print("Prediction preview:", output.resolve())
    print("Ground truth is yellow; predicted defect pixels are red.")
    print("Do not use these sampled metrics as held-out test results.")


if __name__ == "__main__":
    main()
