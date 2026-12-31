"""Train and validate one category-specific PatchCore model on VisA.

Training uses ONLY normal images from the train split. The validation split
contains normal/anomalous images and pixel masks. The held-out test split is
not referenced by this script.

Run this in a dedicated Anomalib environment; see requirements-patchcore.txt.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from anomalib.data import Folder
from anomalib.data.utils import TestSplitMode, ValSplitMode
from anomalib.engine import Engine
from anomalib.models import Patchcore

from patchcore_metrics import build_patchcore_evaluator


def json_safe(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, RuntimeError):
            pass
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and validate one VisA PatchCore category.")
    parser.add_argument("--dataset", default="api/datasets/forgeguard-patchcore-data")
    parser.add_argument("--category", required=True, help="One VisA category, e.g. candle or pcb1.")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--coreset-ratio", type=float, default=0.05)
    parser.add_argument("--num-neighbors", type=int, default=9)
    parser.add_argument(
        "--layers",
        nargs="+",
        choices=("layer1", "layer2", "layer3", "layer4"),
        default=("layer2", "layer3"),
        help=(
            "WideResNet feature layers used by PatchCore. Keep the backbone fixed "
            "when comparing layer combinations."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="runs/forgeguard-patchcore")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError("batch-size must be positive and workers cannot be negative.")
    if not 0.001 <= args.coreset_ratio <= 1.0:
        raise ValueError("--coreset-ratio must be between 0.001 and 1.0.")
    if args.num_neighbors < 1:
        raise ValueError("--num-neighbors must be positive.")
    if not args.layers:
        raise ValueError("--layers must contain at least one WideResNet feature layer.")
    if len(set(args.layers)) != len(args.layers):
        raise ValueError("--layers cannot contain duplicates.")
    layer_order = ["layer1", "layer2", "layer3", "layer4"]
    if args.layers != sorted(args.layers, key=layer_order.index):
        raise ValueError("--layers must be specified in ascending layer order.")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is not available in this Python environment. Rerun with --device cpu.")

    dataset_root = Path(args.dataset).expanduser().resolve()
    category_root = dataset_root / args.category
    required_dirs = [
        category_root / "train" / "good",
        category_root / "val" / "good",
        category_root / "val" / "bad",
        category_root / "val" / "ground_truth",
    ]
    for directory in required_dirs:
        if not directory.is_dir():
            raise FileNotFoundError(
                "PatchCore category folders are missing. Run prepare_patchcore_folders.py first: {}".format(directory)
            )

    train_images = list((category_root / "train" / "good").glob("*"))
    val_good = list((category_root / "val" / "good").glob("*"))
    val_bad = list((category_root / "val" / "bad").glob("*"))
    if not train_images or not val_good or not val_bad:
        raise RuntimeError(
            "Category {} needs normal training images and both normal/anomalous validation images.".format(
                args.category
            )
        )

    output_dir = Path(args.output).expanduser().resolve() / args.category
    output_dir.mkdir(parents=True, exist_ok=True)

    experiment_config = {
        "category": args.category,
        "backbone": "wide_resnet50_2",
        "layers": list(args.layers),
        "pre_trained": True,
        "coreset_sampling_ratio": args.coreset_ratio,
        "num_neighbors": args.num_neighbors,
        "precision": "float32",
        "seed": args.seed,
        "device": args.device,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "training_images_normal_only": len(train_images),
        "validation_normal_images": len(val_good),
        "validation_anomaly_images": len(val_bad),
        "held_out_test_split_used": False,
    }
    config_path = output_dir / "experiment_config.json"
    with config_path.open("w", encoding="utf-8") as stream:
        json.dump(experiment_config, stream, indent=2)

    print("ForgeGuard PatchCore benchmark")
    print("Category:", args.category)
    print("Training images (normal only):", len(train_images))
    print("Validation normal images:", len(val_good))
    print("Validation anomaly images:", len(val_bad))
    print("Device:", args.device)
    print("Backbone: wide_resnet50_2")
    print("Feature layers:", list(args.layers))
    print("Validation metrics: image AUROC/F1Max, pixel AUROC/F1, pixel AUPRO")
    print("Batch size:", args.batch_size)
    print("Coreset sampling ratio:", args.coreset_ratio)
    print("Held-out test split: NOT USED")

    datamodule = Folder(
        name="forgeguard_visa_{}".format(args.category),
        root=category_root,
        normal_dir="train/good",
        normal_test_dir="val/good",
        abnormal_dir="val/bad",
        mask_dir="val/ground_truth",
        train_batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        num_workers=args.workers,
        test_split_mode=TestSplitMode.FROM_DIR,
        val_split_mode=ValSplitMode.SAME_AS_TEST,
        seed=args.seed,
    )

    # Keep this canonical evaluator identical to checkpoint diagnostics.
    evaluator = build_patchcore_evaluator()

    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=list(args.layers),
        pre_trained=True,
        coreset_sampling_ratio=args.coreset_ratio,
        num_neighbors=args.num_neighbors,
        precision="float32",
        evaluator=evaluator,
    )

    engine = Engine(
        accelerator=args.device,
        devices=1,
        max_epochs=1,
        default_root_dir=str(output_dir),
        logger=False,
        enable_checkpointing=True,
    )

    print("\nFitting PatchCore memory bank on normal training images...")
    engine.fit(model=model, datamodule=datamodule)

    print("\nEvaluating on this category's validation split...")
    metrics = engine.test(model=model, datamodule=datamodule, verbose=True)

    metrics_path = output_dir / "validation_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as stream:
        json.dump(json_safe(metrics), stream, indent=2)

    checkpoint_path = output_dir / "patchcore.ckpt"
    checkpoint_saved = False
    trainer = getattr(engine, "trainer", None)
    if trainer is not None:
        try:
            trainer.save_checkpoint(str(checkpoint_path))
            checkpoint_saved = checkpoint_path.is_file()
        except Exception as exc:
            print("WARNING: could not save manual Lightning checkpoint:", exc)

    best_path = getattr(engine, "best_model_path", None)
    print("\nPatchCore category run finished.")
    print("Validation metrics:", metrics_path)
    print("Experiment config:", config_path)
    print("Engine best checkpoint:", best_path or "not exposed by this run")
    print("Manual checkpoint:", checkpoint_path if checkpoint_saved else "not saved")
    print("Do not evaluate the official test split until model/threshold selection is frozen.")


if __name__ == "__main__":
    main()
