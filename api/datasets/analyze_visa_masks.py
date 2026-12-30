"""Quantify how well one enclosing YOLO box represents VisA anomaly masks.

Reports per-category mask fill ratio, box area, disconnected mask regions,
and suspicious samples. This helps decide whether object detection with one
box per image is suitable or whether segmentation / multiple boxes are needed.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import cv2
import numpy as np
from PIL import Image


ANOMALY_LABELS = {"anomaly", "bad", "defect", "defective", "abnormal"}


def resolve_inside(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    if root.resolve() not in candidate.parents:
        raise ValueError("CSV path escapes VisA root: " + relative)
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return candidate


def percentile(values: list[float], value: float) -> float:
    return float(np.percentile(values, value)) if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit VisA masks for YOLO box suitability.")
    parser.add_argument("--visa-root", required=True)
    parser.add_argument("--split-csv", required=True)
    parser.add_argument("--source-split", choices=("train", "test", "all"), default="all")
    parser.add_argument("--report", default="runs/forgeguard/mask-audit.csv")
    parser.add_argument("--low-fill", type=float, default=0.20,
                        help="Flag masks occupying less than this fraction of their enclosing box.")
    parser.add_argument("--large-box", type=float, default=0.50,
                        help="Flag boxes covering more than this fraction of the full image.")
    args = parser.parse_args()

    root = Path(args.visa_root).expanduser().resolve()
    split_csv = Path(args.split_csv).expanduser().resolve()
    if not root.is_dir() or not split_csv.is_file():
        raise FileNotFoundError("Check --visa-root and --split-csv.")

    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    all_records: list[dict[str, object]] = []
    empty_masks: list[str] = []

    with split_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        expected = {"object", "split", "label", "image", "mask"}
        if not reader.fieldnames or not expected.issubset(set(reader.fieldnames)):
            raise ValueError("Expected CSV columns: object, split, label, image, mask.")

        for row in reader:
            source_split = row["split"].strip().casefold()
            if args.source_split != "all" and source_split != args.source_split:
                continue
            if row["label"].strip().casefold() not in ANOMALY_LABELS:
                continue

            category = row["object"].strip()
            image_path = resolve_inside(root, row["image"].strip())
            mask_value = row["mask"].strip()
            if not mask_value or mask_value.casefold() in {"none", "null", "nan"}:
                raise ValueError("Anomaly row has no mask path: " + row["image"])
            mask_path = resolve_inside(root, mask_value)

            with Image.open(image_path) as source:
                width, height = source.size
            with Image.open(mask_path) as source_mask:
                mask_image = source_mask.convert("L")
                if mask_image.size != (width, height):
                    mask_image = mask_image.resize((width, height), Image.Resampling.NEAREST)
                mask = np.asarray(mask_image) > 0

            ys, xs = np.where(mask)
            if len(xs) == 0:
                empty_masks.append(row["image"])
                continue

            x1, x2 = int(xs.min()), int(xs.max()) + 1
            y1, y2 = int(ys.min()), int(ys.max()) + 1
            mask_pixels = int(mask.sum())
            box_pixels = (x2 - x1) * (y2 - y1)
            image_pixels = width * height
            fill_ratio = mask_pixels / box_pixels if box_pixels else 0.0
            box_image_ratio = box_pixels / image_pixels if image_pixels else 0.0

            component_count, _ = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
            components = max(0, int(component_count) - 1)

            record: dict[str, object] = {
                "category": category,
                "source_split": source_split,
                "image": row["image"].strip(),
                "mask_pixels": mask_pixels,
                "box_pixels": box_pixels,
                "mask_fill_ratio": round(fill_ratio, 6),
                "box_image_ratio": round(box_image_ratio, 6),
                "connected_regions": components,
            }
            all_records.append(record)
            grouped[category].append(record)

    fields = [
        "category", "source_split", "image", "mask_pixels", "box_pixels",
        "mask_fill_ratio", "box_image_ratio", "connected_regions",
    ]
    report = Path(args.report).expanduser()
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_records)

    print("VisA anomaly-mask geometry audit")
    print("Source split:", args.source_split)
    print("Anomaly masks analysed:", len(all_records))
    print("Empty anomaly masks:", len(empty_masks))
    print("Categories represented:", len(grouped))
    print()
    print("{:<14} {:>6} {:>12} {:>12} {:>12} {:>12}".format(
        "CATEGORY", "COUNT", "MEDIAN FILL", "P10 FILL", "MULTI-REGION", "MEDIAN BOX %"
    ))

    for category in sorted(grouped):
        rows = grouped[category]
        fills = [float(item["mask_fill_ratio"]) for item in rows]
        box_ratios = [float(item["box_image_ratio"]) for item in rows]
        multi = sum(int(item["connected_regions"]) > 1 for item in rows)
        print("{:<14} {:>6} {:>11.1%} {:>11.1%} {:>11.1%} {:>11.1%}".format(
            category,
            len(rows),
            median(fills),
            percentile(fills, 10),
            multi / len(rows),
            median(box_ratios),
        ))

    fills = [float(item["mask_fill_ratio"]) for item in all_records]
    box_ratios = [float(item["box_image_ratio"]) for item in all_records]
    multi = sum(int(item["connected_regions"]) > 1 for item in all_records)
    low_fill = [item for item in all_records if float(item["mask_fill_ratio"]) < args.low_fill]
    large_boxes = [item for item in all_records if float(item["box_image_ratio"]) > args.large_box]

    print()
    print("OVERALL")
    print("Median mask fill ratio:", "{:.1%}".format(median(fills) if fills else 0))
    print("10th percentile fill ratio:", "{:.1%}".format(percentile(fills, 10)))
    print("Masks with multiple disconnected regions:", "{:.1%}".format(multi / len(all_records) if all_records else 0))
    print("Masks flagged for low box fill (<{:.0%}):".format(args.low_fill), len(low_fill))
    print("Boxes flagged as large (> {:.0%} of image):".format(args.large_box), len(large_boxes))
    print("Detailed CSV report:", report.resolve())

    for title, collection in (("LOW FILL", low_fill[:15]), ("LARGE BOX", large_boxes[:15])):
        if collection:
            print()
            print(title, "examples:")
            for item in collection:
                print(
                    item["category"],
                    item["image"],
                    "fill={:.1%}".format(float(item["mask_fill_ratio"])),
                    "box/image={:.1%}".format(float(item["box_image_ratio"])),
                    "regions=" + str(item["connected_regions"]),
                )

    if empty_masks:
        print()
        print("Empty masks:")
        for path in empty_masks[:20]:
            print(path)


if __name__ == "__main__":
    main()
