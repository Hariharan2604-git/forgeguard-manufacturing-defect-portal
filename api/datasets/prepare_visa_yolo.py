"""Convert the official VisA 2-class-highshot split to YOLO defect-region labels.

The masks are collapsed to one bounding box per image. This creates a simple
single-class anomaly-localization baseline across the dataset's 12 object types.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


ANOMALOUS_LABELS = {"anomaly", "bad", "defect", "defective", "abnormal"}
NORMAL_LABELS = {"normal", "good", "ok", "non_anomalous"}


def safe_source(root: Path, relative_path: str) -> Path:
    candidate = (root / relative_path).resolve()
    if root.resolve() not in candidate.parents and candidate != root.resolve():
        raise ValueError("Dataset CSV path escapes the VisA root: " + relative_path)
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return candidate


def mask_to_yolo_box(mask_path: Path, image_width: int, image_height: int) -> str:
    with Image.open(mask_path) as mask_image:
        mask = np.asarray(mask_image.convert("L")) > 0

    if mask.shape != (image_height, image_width):
        mask_image = Image.open(mask_path).convert("L").resize((image_width, image_height))
        mask = np.asarray(mask_image) > 0

    ys, xs = np.where(mask)
    if len(xs) == 0:
        return ""

    x_min = int(xs.min())
    x_max = int(xs.max()) + 1
    y_min = int(ys.min())
    y_max = int(ys.max()) + 1

    center_x = ((x_min + x_max) / 2) / image_width
    center_y = ((y_min + y_max) / 2) / image_height
    box_width = (x_max - x_min) / image_width
    box_height = (y_max - y_min) / image_height

    # Keep the complete box inside the image after decimal serialization.
    # Pixel-derived edges can otherwise become -0.0000005 after six-decimal rounding.
    half_width = box_width / 2
    half_height = box_height / 2
    center_x = min(max(center_x, half_width), 1.0 - half_width)
    center_y = min(max(center_y, half_height), 1.0 - half_height)

    return "0 {:.10f} {:.10f} {:.10f} {:.10f}".format(
        center_x, center_y, box_width, box_height
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare VisA masks as ForgeGuard YOLO labels.")
    parser.add_argument("--visa-root", required=True, help="Extracted VisA dataset root.")
    parser.add_argument("--split-csv", required=True, help="Official 2cls_highshot.csv split file.")
    parser.add_argument("--output", default="api/datasets/forgeguard-data")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.visa_root).expanduser().resolve()
    split_csv = Path(args.split_csv).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()

    if not root.is_dir():
        raise NotADirectoryError(root)
    if not split_csv.is_file():
        raise FileNotFoundError(split_csv)
    if not 0.05 <= args.val_fraction <= 0.4:
        raise ValueError("--val-fraction must be between 0.05 and 0.4.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Output directory is not empty: " + str(output))

    rows: list[dict[str, str]] = []
    with split_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if header is None:
            raise ValueError("The split CSV is empty.")
        for line_number, values in enumerate(reader, start=2):
            if not values or all(not value.strip() for value in values):
                continue
            if len(values) < 5:
                raise ValueError("Expected five columns in split CSV at line " + str(line_number))
            category, split_name, label, image_rel, mask_rel = [v.strip() for v in values[:5]]
            label_key = label.casefold()
            if label_key not in ANOMALOUS_LABELS and label_key not in NORMAL_LABELS:
                raise ValueError("Unknown image label at line {}: {}".format(line_number, label))
            if split_name.casefold() not in {"train", "test"}:
                raise ValueError("Expected train/test split at line {}: {}".format(line_number, split_name))
            rows.append({
                "category": category,
                "source_split": split_name.casefold(),
                "label": "anomaly" if label_key in ANOMALOUS_LABELS else "normal",
                "image": image_rel,
                "mask": mask_rel,
            })

    if not rows:
        raise ValueError("No image records were found in the split CSV.")

    # Keep the official test split untouched. Create validation from training
    # rows within each product category and image-level label.
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    output_rows: list[tuple[str, dict[str, str]]] = []
    for row in rows:
        if row["source_split"] == "test":
            output_rows.append(("test", row))
        else:
            grouped[(row["category"], row["label"])].append(row)

    rng = random.Random(args.seed)
    for group_rows in grouped.values():
        rng.shuffle(group_rows)
        validation_count = int(round(len(group_rows) * args.val_fraction))
        if len(group_rows) >= 4:
            validation_count = max(1, validation_count)
        validation_count = min(validation_count, max(0, len(group_rows) - 1))
        for index, row in enumerate(group_rows):
            output_rows.append(("val" if index < validation_count else "train", row))

    for split in ("train", "val", "test"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = defaultdict(int)
    for index, (split, row) in enumerate(output_rows):
        image_source = safe_source(root, row["image"])
        category_slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", row["category"]).strip("-").lower()
        image_name = "{}_{:06d}{}".format(category_slug, index, image_source.suffix.lower())
        image_destination = output / "images" / split / image_name
        label_destination = output / "labels" / split / (Path(image_name).stem + ".txt")

        with Image.open(image_source) as image:
            width, height = image.size

        shutil.copy2(image_source, image_destination)

        label_text = ""
        if row["label"] == "anomaly":
            mask_rel = row["mask"]
            if not mask_rel or mask_rel.casefold() in {"none", "null", "nan"}:
                raise ValueError("An anomalous row has no mask path: " + row["image"])
            mask_source = safe_source(root, mask_rel)
            label_text = mask_to_yolo_box(mask_source, width, height)

        label_destination.write_text(label_text + ("\n" if label_text else ""), encoding="utf-8")
        counts[(split, row["label"])] += 1

    print("VisA conversion finished.")
    print("Output:", output)
    for split in ("train", "val", "test"):
        normal_count = counts[(split, "normal")]
        anomaly_count = counts[(split, "anomaly")]
        print("{}: {} normal, {} anomaly".format(split, normal_count, anomaly_count))
    print("YOLO class: 0 = defect_region")
    print("Note: one enclosing box is generated from each anomaly mask. Inspect samples before training.")


if __name__ == "__main__":
    main()
