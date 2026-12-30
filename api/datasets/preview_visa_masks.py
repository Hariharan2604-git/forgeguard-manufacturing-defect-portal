"""Compare original VisA pixel masks with ForgeGuard defect-region boxes.

Samples one training anomaly per object category. Each anomaly tile displays
the original image beside the pixel-mask overlay and its enclosing YOLO box.
This is a label-quality review utility, not model inference.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ANOMALY_LABELS = {"anomaly", "bad", "defect", "defective", "abnormal"}
NORMAL_LABELS = {"normal", "good", "ok", "non_anomalous"}


def resolve_inside(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    if root.resolve() not in candidate.parents:
        raise ValueError("CSV path escapes VisA root: " + relative)
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return candidate


def load_font(size: int):
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    return ImageFont.load_default()


def fit(image: Image.Image, width: int, height: int) -> Image.Image:
    image = image.convert("RGB")
    scale = min(width / image.width, height / image.height)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def mask_overlay_and_box(image: Image.Image, mask_path: Path) -> tuple[Image.Image, tuple[int, int, int, int] | None]:
    base = image.convert("RGB")
    with Image.open(mask_path) as mask_source:
        mask_image = mask_source.convert("L")
        if mask_image.size != base.size:
            mask_image = mask_image.resize(base.size, Image.Resampling.NEAREST)
        mask = np.asarray(mask_image) > 0

    ys, xs = np.where(mask)
    if len(xs) == 0:
        return base, None

    x1 = int(xs.min())
    y1 = int(ys.min())
    x2 = int(xs.max()) + 1
    y2 = int(ys.max()) + 1

    color = np.zeros((base.height, base.width, 4), dtype=np.uint8)
    color[mask] = (255, 190, 35, 105)
    overlay = Image.alpha_composite(base.convert("RGBA"), Image.fromarray(color, "RGBA")).convert("RGB")
    draw = ImageDraw.Draw(overlay)
    draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline="#ff4d5a", width=max(2, base.width // 500))
    return overlay, (x1, y1, x2, y2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare VisA anomaly masks with ForgeGuard YOLO boxes.")
    parser.add_argument("--visa-root", required=True)
    parser.add_argument("--split-csv", required=True)
    parser.add_argument("--source-split", default="train", choices=("train", "test"))
    parser.add_argument("--output", default="runs/forgeguard/visa-mask-review.jpg")
    parser.add_argument("--normal-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.visa_root).expanduser().resolve()
    split_csv = Path(args.split_csv).expanduser().resolve()
    if not root.is_dir() or not split_csv.is_file():
        raise FileNotFoundError("Check --visa-root and --split-csv paths.")

    grouped_anomalies: dict[str, list[dict[str, str]]] = defaultdict(list)
    normal_rows: list[dict[str, str]] = []

    with split_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        expected = {"object", "split", "label", "image", "mask"}
        if not reader.fieldnames or not expected.issubset(set(reader.fieldnames)):
            raise ValueError("Expected VisA CSV columns: object, split, label, image, mask.")

        for row in reader:
            if row["split"].strip().casefold() != args.source_split:
                continue
            label = row["label"].strip().casefold()
            if label in ANOMALY_LABELS:
                grouped_anomalies[row["object"].strip()].append(row)
            elif label in NORMAL_LABELS:
                normal_rows.append(row)

    rng = random.Random(args.seed)
    selected: list[tuple[dict[str, str], str]] = []
    for category in sorted(grouped_anomalies):
        selected.append((rng.choice(grouped_anomalies[category]), "anomaly"))

    rng.shuffle(normal_rows)
    selected.extend((row, "normal") for row in normal_rows[:max(0, args.normal_count)])

    if not selected:
        raise RuntimeError("No matching VisA rows found for the selected source split.")

    columns = 4
    tile_width = 460
    tile_height = 245
    header_height = 34
    rows_count = (len(selected) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_width, rows_count * tile_height), "#081a27")
    draw = ImageDraw.Draw(sheet)
    title_font = load_font(14)
    label_font = load_font(11)
    small_font = load_font(9)

    anomaly_count = 0
    normal_count = 0
    empty_masks = []

    for index, (row, kind) in enumerate(selected):
        col = index % columns
        row_index = index // columns
        x0 = col * tile_width
        y0 = row_index * tile_height
        draw.rectangle((x0 + 4, y0 + 4, x0 + tile_width - 4, y0 + tile_height - 4),
                       fill="#102a3a", outline="#29485a", width=2)

        category = row["object"].strip()
        title = category + (" · ANOMALY" if kind == "anomaly" else " · NORMAL")
        draw.text((x0 + 12, y0 + 10), title, fill="#e0edf3", font=title_font)

        image_path = resolve_inside(root, row["image"].strip())
        with Image.open(image_path) as source:
            original = source.convert("RGB")

        panel_w = 210
        panel_h = 160
        panel_y = y0 + header_height
        left_x = x0 + 12
        right_x = x0 + 238
        original_preview = fit(original, panel_w, panel_h)
        left_y = panel_y + (panel_h - original_preview.height) // 2
        sheet.paste(original_preview, (left_x, left_y))
        draw.rectangle((left_x, left_y, left_x + original_preview.width - 1,
                        left_y + original_preview.height - 1), outline="#6e8797", width=2)
        draw.text((left_x, y0 + tile_height - 31), "ORIGINAL IMAGE", fill="#9db4c1", font=small_font)

        if kind == "anomaly":
            anomaly_count += 1
            mask_relative = row["mask"].strip()
            if not mask_relative or mask_relative.casefold() in {"none", "null", "nan"}:
                raise ValueError("Missing anomaly mask for " + row["image"])
            mask_path = resolve_inside(root, mask_relative)
            overlay, box = mask_overlay_and_box(original, mask_path)
            if box is None:
                empty_masks.append(row["image"])
            overlay_preview = fit(overlay, panel_w, panel_h)
            right_y = panel_y + (panel_h - overlay_preview.height) // 2
            sheet.paste(overlay_preview, (right_x, right_y))
            draw.rectangle((right_x, right_y, right_x + overlay_preview.width - 1,
                            right_y + overlay_preview.height - 1), outline="#6e8797", width=2)
            draw.text((right_x, y0 + tile_height - 31), "YELLOW MASK + INNER RED YOLO BOX",
                      fill="#ffb5aa", font=small_font)
        else:
            normal_count += 1
            blank = Image.new("RGB", (panel_w, panel_h), "#0a1d2b")
            sheet.paste(blank, (right_x, panel_y))
            draw.rectangle((right_x, panel_y, right_x + panel_w - 1, panel_y + panel_h - 1),
                           outline="#34566a", width=2)
            draw.text((right_x + 12, panel_y + 65), "NO DEFECT MASK", fill="#7fc9a4", font=label_font)
            draw.text((right_x, y0 + tile_height - 31), "EXPECTED NORMAL SAMPLE",
                      fill="#7fc9a4", font=small_font)

        draw.text((x0 + 12, y0 + tile_height - 15), image_path.name[:62],
                  fill="#718b9b", font=small_font)

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=93)

    print("VisA mask comparison created:", output.resolve())
    print("Anomaly examples:", anomaly_count)
    print("Normal examples:", normal_count)
    print("Anomaly object categories represented:", len(grouped_anomalies))
    print("Anomaly masks with no non-zero pixels in selected examples:", len(empty_masks))
    for item in empty_masks:
        print("EMPTY MASK:", item)
    print("Yellow overlay = original pixel-level anomaly mask.")
    print("Red inner rectangle = enclosing box used by the YOLO converter.")
    print("Outer tile borders are layout only, not defect annotations.")


if __name__ == "__main__":
    main()
