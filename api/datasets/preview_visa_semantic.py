"""Create a contact sheet showing VisA images and binary semantic mask overlays."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def load_font(size: int):
    for candidate in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview ForgeGuard semantic PNG mask labels.")
    parser.add_argument("--dataset", default="api/datasets/forgeguard-semantic-data")
    parser.add_argument("--split", default="train", choices=("train", "val", "test"))
    parser.add_argument("--output", default="runs/forgeguard-semantic/semantic-mask-review.jpg")
    parser.add_argument("--normal-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.dataset).expanduser().resolve()
    manifest = root / "manifest.csv"
    if not manifest.is_file():
        raise FileNotFoundError("Dataset manifest not found: {}".format(manifest))

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    normals: list[dict[str, str]] = []
    with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            if row["split"] != args.split:
                continue
            if row["label"] == "anomaly":
                grouped[row["category"]].append(row)
            else:
                normals.append(row)

    rng = random.Random(args.seed)
    selected: list[dict[str, str]] = []
    for category in sorted(grouped):
        selected.append(rng.choice(grouped[category]))
    rng.shuffle(normals)
    selected.extend(normals[:max(0, args.normal_count)])

    if not selected:
        raise RuntimeError("No samples were found in the requested split.")

    columns = 4
    tile_width = 460
    tile_height = 245
    header_height = 34
    row_count = (len(selected) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_width, row_count * tile_height), "#081a27")
    draw = ImageDraw.Draw(sheet)
    title_font = load_font(14)
    small_font = load_font(10)

    for index, row in enumerate(selected):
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

        filename = row["filename"]
        category = row["category"]
        kind = row["label"].upper()
        draw.text((x0 + 12, y0 + 10), "{} · {}".format(category, kind), fill="#e0edf3", font=title_font)

        image_path = root / "images" / args.split / filename
        mask_path = root / "masks" / args.split / (Path(filename).stem + ".png")
        with Image.open(image_path) as source:
            original = source.convert("RGB")
        with Image.open(mask_path) as source_mask:
            mask = source_mask.convert("L")

        panel_width = 210
        panel_height = 160
        panel_y = y0 + header_height
        left_x = x0 + 12
        right_x = x0 + 238

        original_preview = fit(original, panel_width, panel_height)
        left_y = panel_y + (panel_height - original_preview.height) // 2
        sheet.paste(original_preview, (left_x, left_y))
        draw.rectangle(
            (left_x, left_y, left_x + original_preview.width - 1, left_y + original_preview.height - 1),
            outline="#6e8797",
            width=2,
        )

        mask_overlay = original.copy().convert("RGBA")
        resized_mask = mask.resize(original.size, Image.Resampling.NEAREST)
        mask_rgba = Image.new("RGBA", original.size, (255, 64, 75, 0))
        mask_pixels = resized_mask.load()
        alpha_pixels = mask_rgba.load()
        mask_count = 0
        for y in range(original.height):
            for x in range(original.width):
                if mask_pixels[x, y] > 0:
                    alpha_pixels[x, y] = (255, 64, 75, 125)
                    mask_count += 1
        mask_overlay = Image.alpha_composite(mask_overlay, mask_rgba).convert("RGB")
        overlay_preview = fit(mask_overlay, panel_width, panel_height)
        right_y = panel_y + (panel_height - overlay_preview.height) // 2
        sheet.paste(overlay_preview, (right_x, right_y))
        draw.rectangle(
            (right_x, right_y, right_x + overlay_preview.width - 1, right_y + overlay_preview.height - 1),
            outline="#6e8797",
            width=2,
        )

        draw.text((left_x, y0 + tile_height - 31), "ORIGINAL IMAGE", fill="#9db4c1", font=small_font)
        draw.text((right_x, y0 + tile_height - 31), "SEMANTIC MASK OVERLAY", fill="#ffb5aa", font=small_font)
        draw.text(
            (x0 + 12, y0 + tile_height - 15),
            "{} · {:,} defect pixels".format(filename, mask_count),
            fill="#718b9b",
            font=small_font,
        )

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=93)
    print("Semantic mask preview created:", output.resolve())
    print("Images previewed:", len(selected))
    print("Anomaly categories represented:", len(grouped))
    print("Red overlay = exact binary mask pixels (class ID 1).")
    print("Normal images should have no red overlay.")


if __name__ == "__main__":
    main()
