"""Prepare VisA for binary semantic segmentation with YOLO26-sem.

Creates paired RGB images and single-channel PNG masks:
    0 = background / normal surface
    1 = anomalous region

The official test split is preserved. A stratified validation split is drawn
from the official training rows, grouped by product subset and image label.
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


ANOMALY_LABELS = {"anomaly", "bad", "defect", "defective", "abnormal"}
NORMAL_LABELS = {"normal", "good", "ok", "non_anomalous"}


def safe_source(root: Path, relative_path: str) -> Path:
    candidate = (root / relative_path).resolve()
    if root.resolve() not in candidate.parents:
        raise ValueError("Dataset CSV path escapes the VisA root: " + relative_path)
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return candidate


def binary_mask(mask_path: Path, image_width: int, image_height: int) -> np.ndarray:
    with Image.open(mask_path) as source:
        mask = source.convert("L")
        if mask.size != (image_width, image_height):
            mask = mask.resize((image_width, image_height), Image.Resampling.NEAREST)
        values = np.asarray(mask)
    return (values > 0).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert VisA image-level splits and pixel masks to ForgeGuard semantic PNG masks."
    )
    parser.add_argument("--visa-root", required=True, help="Extracted VisA dataset root.")
    parser.add_argument("--split-csv", required=True, help="Official 2cls_highshot.csv split file.")
    parser.add_argument("--output", default="api/datasets/forgeguard-semantic-data")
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
        raise FileExistsError(
            "Output directory is not empty: {}. Choose a new output path or move it first.".format(output)
        )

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

            category, split_name, label, image_rel, mask_rel = [value.strip() for value in values[:5]]
            label_key = label.casefold()
            if label_key not in ANOMALY_LABELS and label_key not in NORMAL_LABELS:
                raise ValueError("Unknown image label at line {}: {}".format(line_number, label))
            if split_name.casefold() not in {"train", "test"}:
                raise ValueError("Expected train/test split at line {}: {}".format(line_number, split_name))

            rows.append({
                "category": category,
                "source_split": split_name.casefold(),
                "label": "anomaly" if label_key in ANOMALY_LABELS else "normal",
                "image": image_rel,
                "mask": mask_rel,
            })

    if not rows:
        raise ValueError("No image records were found in the split CSV.")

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
        (output / "masks" / split).mkdir(parents=True, exist_ok=True)

    counts: dict[tuple[str, str], int] = defaultdict(int)
    mask_pixels: dict[str, int] = defaultdict(int)
    empty_anomaly_masks: list[str] = []
    manifest_path = output / "manifest.csv"

    with manifest_path.open("w", encoding="utf-8", newline="") as manifest_stream:
        writer = csv.DictWriter(
            manifest_stream,
            fieldnames=["filename", "split", "category", "label", "source_image", "source_mask"],
        )
        writer.writeheader()

        for index, (split, row) in enumerate(output_rows):
            image_source = safe_source(root, row["image"])
            category_slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", row["category"]).strip("-").lower()
            filename = "{}_{:06d}{}".format(category_slug, index, image_source.suffix.lower())
            image_destination = output / "images" / split / filename
            mask_destination = output / "masks" / split / (Path(filename).stem + ".png")

            with Image.open(image_source) as image:
                width, height = image.size
            # Preserve source image bytes/quality; only the masks are transformed.
            shutil.copy2(image_source, image_destination)

            semantic = np.zeros((height, width), dtype=np.uint8)
            mask_relative = row["mask"]

            if row["label"] == "anomaly":
                if not mask_relative or mask_relative.casefold() in {"none", "null", "nan"}:
                    raise ValueError("Anomaly row has no mask path: " + row["image"])
                source_mask = safe_source(root, mask_relative)
                semantic = binary_mask(source_mask, width, height)
                if int(semantic.sum()) == 0:
                    empty_anomaly_masks.append(row["image"])

            mask_pixels[split] += int(semantic.sum())
            Image.fromarray(semantic, mode="L").save(mask_destination, format="PNG")

            counts[(split, row["label"])] += 1
            writer.writerow({
                "filename": filename,
                "split": split,
                "category": row["category"],
                "label": row["label"],
                "source_image": row["image"],
                "source_mask": mask_relative,
            })

    print("ForgeGuard semantic dataset conversion finished.")
    print("Output:", output)
    print("Manifest:", manifest_path)
    print("Mask pixel values: 0 = background, 1 = defect_region")
    print()
    for split in ("train", "val", "test"):
        normal_count = counts[(split, "normal")]
        anomaly_count = counts[(split, "anomaly")]
        print("{}: {} normal, {} anomaly, {} total, {:,} defect pixels".format(
            split,
            normal_count,
            anomaly_count,
            normal_count + anomaly_count,
            mask_pixels[split],
        ))

    print()
    print("Anomaly rows with empty masks:", len(empty_anomaly_masks))
    for path in empty_anomaly_masks[:20]:
        print("EMPTY ANOMALY MASK:", path)
    print("Images and masks are paired by identical filename stem.")
    print("The official test rows were preserved; validation was sampled only from official training rows.")


if __name__ == "__main__":
    main()
