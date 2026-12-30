"""Create a contact sheet to visually audit converted ForgeGuard YOLO labels.

Samples one anomaly image per available category plus a few normal images.
The output is for human annotation review; it does not train or evaluate a model.
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def category_from_stem(stem: str) -> str:
    match = re.match(r"^(.*)_\d{6}$", stem)
    return match.group(1) if match else stem


def fit_image(image: Image.Image, width: int, height: int) -> tuple[Image.Image, float, int, int]:
    image = image.convert("RGB")
    scale = min(width / image.width, height / image.height)
    new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    resized = image.resize(new_size, Image.Resampling.LANCZOS)
    offset_x = (width - new_size[0]) // 2
    offset_y = (height - new_size[1]) // 2
    return resized, scale, offset_x, offset_y


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview converted YOLO anomaly boxes.")
    parser.add_argument("--dataset", default="api/datasets/forgeguard-data")
    parser.add_argument("--split", default="train", choices=("train", "val", "test"))
    parser.add_argument("--output", default="runs/forgeguard/annotation-review.jpg")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--normal-count", type=int, default=4)
    args = parser.parse_args()

    root = Path(args.dataset).expanduser().resolve()
    image_dir = root / "images" / args.split
    label_dir = root / "labels" / args.split
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(f"Missing image or label directory for split: {args.split}")

    randomizer = random.Random(args.seed)
    positives_by_category: dict[str, list[tuple[Path, Path]]] = {}
    normal_images: list[tuple[Path, Path]] = []

    for label_path in sorted(label_dir.glob("*.txt")):
        image_path = next(
            (image_dir / (label_path.stem + suffix) for suffix in IMAGE_EXTENSIONS
             if (image_dir / (label_path.stem + suffix)).is_file()),
            None,
        )
        if image_path is None:
            continue

        lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if lines:
            category = category_from_stem(label_path.stem)
            positives_by_category.setdefault(category, []).append((image_path, label_path))
        else:
            normal_images.append((image_path, label_path))

    selected: list[tuple[Path, Path, str]] = []
    for category in sorted(positives_by_category):
        choices = positives_by_category[category]
        selected_image, selected_label = randomizer.choice(choices)
        selected.append((selected_image, selected_label, category + " · ANOMALY"))

    randomizer.shuffle(normal_images)
    for image_path, label_path in normal_images[: max(0, args.normal_count)]:
        selected.append((image_path, label_path, category_from_stem(label_path.stem) + " · NORMAL"))

    if not selected:
        raise RuntimeError("No matching images and labels were found to preview.")

    columns = 4
    tile_width = 360
    tile_height = 270
    header_height = 34
    rows = (len(selected) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), "#081a27")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
        small_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 11)
    except OSError:
        font = ImageFont.load_default()
        small_font = ImageFont.load_default()

    for index, (image_path, label_path, title) in enumerate(selected):
        col = index % columns
        row = index // columns
        x0 = col * tile_width
        y0 = row * tile_height
        draw.rectangle((x0 + 5, y0 + 5, x0 + tile_width - 5, y0 + tile_height - 5),
                       fill="#102a3a", outline="#29485a", width=2)
        display_title = title[:42]
        draw.text((x0 + 14, y0 + 12), display_title, fill="#dce9ef", font=font)

        with Image.open(image_path) as source:
            original_width, original_height = source.size
            preview, scale, offset_x, offset_y = fit_image(source, tile_width - 28, tile_height - header_height - 20)

        image_x = x0 + 14
        image_y = y0 + header_height
        sheet.paste(preview, (image_x + offset_x, image_y + offset_y))
        # This is only the contact-sheet tile border, not an anomaly annotation.
        border_color = "#36d49a" if "NORMAL" in title else "#648092"
        draw.rectangle(
            (image_x + offset_x, image_y + offset_y,
             image_x + offset_x + preview.width - 1,
             image_y + offset_y + preview.height - 1),
            outline=border_color,
            width=2,
        )

        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            values = list(map(float, line.split()))
            if len(values) != 5:
                continue
            class_id, center_x, center_y, box_width, box_height = values
            left = (center_x - box_width / 2) * original_width
            top = (center_y - box_height / 2) * original_height
            right = (center_x + box_width / 2) * original_width
            bottom = (center_y + box_height / 2) * original_height

            draw_left = image_x + offset_x + left * scale
            draw_top = image_y + offset_y + top * scale
            draw_right = image_x + offset_x + right * scale
            draw_bottom = image_y + offset_y + bottom * scale
            draw.rectangle((draw_left, draw_top, draw_right, draw_bottom),
                           outline="#ff4d5a", width=4)
            draw.text((draw_left + 3, max(image_y + offset_y, draw_top - 16)),
                      "defect_region", fill="#ffffff", font=small_font,
                      stroke_width=2, stroke_fill="#8d1722")

        draw.text((x0 + 14, y0 + tile_height - 20),
                  image_path.name[:48], fill="#89a4b4", font=small_font)

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=92)
    print("Visual annotation review created:", output.resolve())
    print("Images previewed:", len(selected))
    print("Anomaly categories represented:", len(positives_by_category))
    print("Anomaly boxes are outlined in red; normal examples have no box.")
    print("Inspect that each red box covers the visible defect region without excessive background.")


if __name__ == "__main__":
    main()
