"""Audit ForgeGuard paired semantic image/PNG-mask datasets."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit ForgeGuard semantic images and PNG masks.")
    parser.add_argument("--dataset", default="api/datasets/forgeguard-semantic-data")
    args = parser.parse_args()

    root = Path(args.dataset).expanduser().resolve()
    manifest_path = root / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError("Dataset manifest not found: {}".format(manifest_path))

    manifest: list[dict[str, str]] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        expected = {"filename", "split", "category", "label", "source_image", "source_mask"}
        if not reader.fieldnames or not expected.issubset(set(reader.fieldnames)):
            raise ValueError("Manifest is missing required columns: {}".format(sorted(expected)))
        manifest.extend(reader)

    global_errors: list[str] = []
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    category_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for row in manifest:
        split = row["split"]
        filename = row["filename"]
        category = row["category"]
        label = row["label"]
        image_path = root / "images" / split / filename
        mask_path = root / "masks" / split / (Path(filename).stem + ".png")

        counts[split]["manifest_rows"] += 1
        counts[split][label] += 1
        category_counts[category][split + "_" + label] += 1

        if not image_path.is_file():
            global_errors.append("Missing image: {}".format(image_path))
            continue
        if not mask_path.is_file():
            global_errors.append("Missing mask: {}".format(mask_path))
            continue

        try:
            with Image.open(image_path) as image:
                image_size = image.size
            with Image.open(mask_path) as mask_image:
                if mask_image.mode != "L":
                    global_errors.append("Mask is not single-channel grayscale: {}".format(mask_path))
                mask_size = mask_image.size
                mask = np.asarray(mask_image)
        except Exception as exc:
            global_errors.append("Unreadable image/mask {}: {}".format(filename, exc))
            continue

        if image_size != mask_size:
            global_errors.append(
                "Dimension mismatch {}: image={}, mask={}".format(filename, image_size, mask_size)
            )
            continue

        unique_values = set(int(value) for value in np.unique(mask))
        if not unique_values.issubset({0, 1}):
            global_errors.append("Unexpected mask class IDs {} in {}".format(sorted(unique_values), mask_path))
            continue

        defect_pixels = int(np.count_nonzero(mask == 1))
        total_pixels = int(mask.size)
        counts[split]["defect_pixels"] += defect_pixels
        counts[split]["total_pixels"] += total_pixels

        if label == "normal" and defect_pixels != 0:
            global_errors.append("Normal sample has defect pixels: {}".format(filename))
        if label == "anomaly" and defect_pixels == 0:
            counts[split]["empty_anomaly_masks"] += 1
            global_errors.append("Anomalous image has an empty mask: {}".format(filename))

    print("FORGEGUARD SEMANTIC DATASET AUDIT")
    print("Dataset:", root)
    print("Manifest rows:", len(manifest))
    print()
    print("{:<6} {:>8} {:>8} {:>8} {:>11} {:>14}".format(
        "SPLIT", "IMAGES", "NORMAL", "ANOMALY", "DEFECT PX", "DEFECT PIXEL %"
    ))

    for split in ("train", "val", "test"):
        data = counts[split]
        total_pixels = data["total_pixels"]
        defect_pixels = data["defect_pixels"]
        ratio = defect_pixels / total_pixels if total_pixels else 0.0
        print("{:<6} {:>8} {:>8} {:>8} {:>11,} {:>13.4%}".format(
            split,
            data["manifest_rows"],
            data["normal"],
            data["anomaly"],
            defect_pixels,
            ratio,
        ))
        print("       empty anomaly masks:", data["empty_anomaly_masks"])

    print()
    print("Category image counts:")
    for category in sorted(category_counts):
        values = category_counts[category]
        total = sum(value for value in values.values())
        print("  {:<14} {:>5} images".format(category, total))

    print()
    if global_errors:
        print("AUDIT FAILED — {} issue(s)".format(len(global_errors)))
        for error in global_errors[:100]:
            print("ERROR:", error)
        if len(global_errors) > 100:
            print("... {} additional errors".format(len(global_errors) - 100))
        raise SystemExit(1)

    print("AUDIT PASSED: all manifest images have matching grayscale PNG masks.")
    print("All masks have matching dimensions and only class IDs 0 (background) and 1 (defect_region).")


if __name__ == "__main__":
    main()
