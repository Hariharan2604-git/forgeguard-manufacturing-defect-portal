"""Evaluate YOLO26 semantic defect segmentation on every validation image.

This is a full validation-split diagnostic. It intentionally refuses the test
split so model selection cannot accidentally consume the held-out benchmark.
Scores use hard predicted class maps; no pixel AUROC is reported because the
Ultralytics semantic result exposes class IDs rather than calibrated logits.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from ultralytics import YOLO


def divide(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def binary_metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)
    iou_fg = divide(tp, tp + fp + fn)
    iou_bg = divide(tn, tn + fp + fn)
    dice = divide(2 * tp, 2 * tp + fp + fn)
    return {
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2,
        "defect_iou": iou_fg,
        "background_iou": iou_bg,
        "miou": (iou_fg + iou_bg) / 2,
        "defect_dice": dice,
        "pixel_accuracy": divide(tp + tn, tp + fp + fn + tn),
    }


def image_ranking_metrics(labels: list[int], scores: list[float]) -> dict[str, float | None]:
    if len(set(labels)) < 2:
        return {"image_auroc": None, "image_average_precision": None}
    return {
        "image_auroc": float(roc_auc_score(labels, scores)),
        "image_average_precision": float(average_precision_score(labels, scores)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-split YOLO26 semantic validation benchmark.")
    parser.add_argument("--model", required=True, help="Path to the trained semantic checkpoint.")
    parser.add_argument("--dataset", default="api/datasets/forgeguard-semantic-data")
    parser.add_argument("--split", choices=("val",), default="val",
                        help="Only validation is allowed here; the held-out test split stays untouched.")
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--output", default="runs/forgeguard-benchmark/yolo-weighted")
    parser.add_argument("--save-masks", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    root = Path(args.dataset).expanduser().resolve()
    model_path = Path(args.model).expanduser().resolve()
    manifest_path = root / "manifest.csv"
    if not model_path.is_file():
        raise FileNotFoundError("Model checkpoint not found: {}".format(model_path))
    if not manifest_path.is_file():
        raise FileNotFoundError("Semantic manifest not found: {}".format(manifest_path))
    if args.batch < 1 or args.imgsz < 64:
        raise ValueError("batch must be positive and imgsz must be at least 64.")

    rows: list[dict[str, str]] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "val":
                rows.append(row)
    rows.sort(key=lambda row: (row["category"], row["filename"]))
    if not rows:
        raise RuntimeError("No validation rows were found in the manifest.")

    image_paths = [root / "images" / "val" / row["filename"] for row in rows]
    mask_paths = [root / "masks" / "val" / (Path(row["filename"]).stem + ".png") for row in rows]
    for path in [*image_paths, *mask_paths]:
        if not path.is_file():
            raise FileNotFoundError(path)

    output = Path(args.output).expanduser().resolve()
    predicted_mask_dir = output / "predicted_masks"
    if args.save_masks:
        predicted_mask_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(model_path), task="semantic")
    predictions = model.predict(
        source=[str(path) for path in image_paths],
        stream=True,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        verbose=False,
    )

    totals: dict[str, int] = defaultdict(int)
    categories: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "tp": 0, "fp": 0, "fn": 0, "tn": 0,
        "image_labels": [], "image_scores": [],
        "images": 0, "anomaly_images": 0, "zero_predicted_images": 0,
    })
    image_rows: list[dict[str, Any]] = []

    for index, (row, image_path, mask_path, prediction) in enumerate(
        zip(rows, image_paths, mask_paths, predictions, strict=True),
        start=1,
    ):
        semantic = getattr(prediction, "semantic_mask", None)
        if semantic is None:
            raise RuntimeError(
                "No semantic_mask was returned for {}. Ensure this is a YOLO26-sem checkpoint.".format(image_path)
            )

        predicted_class_map = semantic.data
        if hasattr(predicted_class_map, "detach"):
            predicted_class_map = predicted_class_map.detach().cpu().numpy()
        predicted_class_map = np.asarray(predicted_class_map).squeeze()
        if predicted_class_map.ndim != 2:
            raise RuntimeError("Expected a 2D semantic map, received {}".format(predicted_class_map.shape))

        with Image.open(mask_path) as mask_image:
            ground_truth = np.asarray(mask_image.convert("L")) == 1
        if predicted_class_map.shape != ground_truth.shape:
            resized = Image.fromarray(predicted_class_map.astype(np.uint8), mode="L")
            resized = resized.resize(
                (ground_truth.shape[1], ground_truth.shape[0]),
                Image.Resampling.NEAREST,
            )
            predicted_class_map = np.asarray(resized)
        predicted = predicted_class_map == 1

        tp = int(np.logical_and(predicted, ground_truth).sum())
        fp = int(np.logical_and(predicted, ~ground_truth).sum())
        fn = int(np.logical_and(~predicted, ground_truth).sum())
        tn = int(np.logical_and(~predicted, ~ground_truth).sum())
        category = row["category"]
        bucket = categories[category]
        for key, value in (("tp", tp), ("fp", fp), ("fn", fn), ("tn", tn)):
            bucket[key] += value
            totals[key] += value

        label = int(row["label"] == "anomaly")
        score = float(predicted.mean())
        bucket["image_labels"].append(label)
        bucket["image_scores"].append(score)
        bucket["images"] += 1
        bucket["anomaly_images"] += label
        bucket["zero_predicted_images"] += int(not predicted.any())

        image_iou = divide(tp, tp + fp + fn)
        image_rows.append({
            "category": category,
            "filename": row["filename"],
            "ground_truth_label": row["label"],
            "ground_truth_defect_pixels": int(ground_truth.sum()),
            "predicted_defect_pixels": int(predicted.sum()),
            "predicted_anomaly_fraction": score,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "defect_iou": image_iou,
        })

        if args.save_masks:
            Image.fromarray(predicted.astype(np.uint8) * 255, mode="L").save(
                predicted_mask_dir / (Path(row["filename"]).stem + ".png")
            )

        if index % 100 == 0 or index == len(rows):
            print("Processed {}/{} validation images".format(index, len(rows)))

    overall = binary_metrics(totals["tp"], totals["fp"], totals["fn"], totals["tn"])
    all_image_labels = [int(item["ground_truth_label"] == "anomaly") for item in image_rows]
    all_image_scores = [float(item["predicted_anomaly_fraction"]) for item in image_rows]
    overall.update(image_ranking_metrics(all_image_labels, all_image_scores))
    overall.update({
        "images": len(rows),
        "anomaly_images": sum(all_image_labels),
        "normal_images": len(rows) - sum(all_image_labels),
        "zero_predicted_defect_images": sum(
            int(item["predicted_defect_pixels"] == 0) for item in image_rows
        ),
        "tp": totals["tp"],
        "fp": totals["fp"],
        "fn": totals["fn"],
        "tn": totals["tn"],
    })

    category_summaries: list[dict[str, Any]] = []
    for category in sorted(categories):
        bucket = categories[category]
        summary: dict[str, Any] = {"category": category}
        summary.update(binary_metrics(bucket["tp"], bucket["fp"], bucket["fn"], bucket["tn"]))
        summary.update(image_ranking_metrics(bucket["image_labels"], bucket["image_scores"]))
        summary.update({
            "images": bucket["images"],
            "anomaly_images": bucket["anomaly_images"],
            "zero_predicted_defect_images": bucket["zero_predicted_images"],
            "tp": bucket["tp"], "fp": bucket["fp"], "fn": bucket["fn"], "tn": bucket["tn"],
        })
        category_summaries.append(summary)

    metric_keys = [
        "precision", "recall", "specificity", "balanced_accuracy",
        "defect_iou", "background_iou", "miou", "defect_dice", "pixel_accuracy",
        "image_auroc", "image_average_precision",
    ]
    macro = {
        key: mean(float(item[key]) for item in category_summaries if item[key] is not None)
        if any(item[key] is not None for item in category_summaries) else None
        for key in metric_keys
    }

    with (output / "per_image.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(image_rows[0].keys()))
        writer.writeheader()
        writer.writerows(image_rows)

    with (output / "per_category.csv").open("w", encoding="utf-8", newline="") as stream:
        fieldnames = ["category", *category_summaries[0].keys()]
        fieldnames = list(dict.fromkeys(fieldnames))
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(category_summaries)

    report = {
        "model": str(model_path),
        "split": "val",
        "note": "Full validation split. Image AUROC/AP use predicted defect-area fraction as an image-level ranking score. Pixel metrics use hard class maps; no pixel AUROC is claimed.",
        "overall_micro": overall,
        "category_macro": macro,
        "per_category": category_summaries,
    }
    with (output / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)

    print("\nFULL VALIDATION SUMMARY")
    for key, value in overall.items():
        if isinstance(value, float):
            print("{:<32} {:.6f}".format(key, value))
        else:
            print("{:<32} {}".format(key, value))
    print("\nCATEGORY-MACRO SUMMARY")
    for key, value in macro.items():
        print("{:<32} {}".format(key, "N/A" if value is None else "{:.6f}".format(value)))
    print("\nPer-category CSV:", output / "per_category.csv")
    print("Per-image CSV:", output / "per_image.csv")
    print("Summary JSON:", output / "summary.json")
    if args.save_masks:
        print("Predicted masks:", predicted_mask_dir)
    print("The held-out test split was not read.")


if __name__ == "__main__":
    main()
