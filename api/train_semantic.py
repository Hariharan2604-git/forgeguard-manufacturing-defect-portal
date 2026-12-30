"""Train the ForgeGuard binary semantic segmentation model on VisA.

Mask pixel IDs:
    0 = background / normal surface
    1 = defect_region

The official test split is not evaluated during routine training. Use the
separate evaluate_semantic.py command only after model selection is complete.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import yaml
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ForgeGuard semantic segmentation model.")
    parser.add_argument(
        "--data",
        default="api/datasets/forgeguard-semantic.yaml",
        help="Semantic dataset YAML.",
    )
    parser.add_argument(
        "--weights",
        default="yolo26n-sem-ade20k.pt",
        help="Pretrained YOLO26 semantic segmentation checkpoint.",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", default="mps", help="cpu, mps, 0, or another Ultralytics device selector.")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--project", default="runs/forgeguard-semantic")
    parser.add_argument("--name", default="visa-semantic-baseline")
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument(
        "--cls-pw", type=float, default=0.25,
        help="Pixel-frequency class-weighting power (0 disables; start with 0.25 for sparse defects).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = Path(args.data).expanduser().resolve()
    if not dataset.is_file():
        raise FileNotFoundError("Dataset YAML not found: {}".format(dataset))

    if args.epochs < 1 or args.imgsz < 64 or args.batch < 1 or args.workers < 0:
        raise ValueError("epochs, batch must be positive; imgsz must be >=64 and workers >=0.")
    if not 0.0 <= args.cls_pw <= 1.0:
        raise ValueError("--cls-pw must be between 0.0 and 1.0.")

    with dataset.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}

    dataset_root = Path(str(config.get("path", "./forgeguard-semantic-data"))).expanduser()
    if not dataset_root.is_absolute():
        dataset_root = (dataset.parent / dataset_root).resolve()
    config["path"] = str(dataset_root)

    if "masks_dir" not in config:
        raise ValueError("Semantic dataset YAML must define masks_dir for PNG semantic masks.")
    if len(config.get("names", {})) != 2:
        raise ValueError("ForgeGuard baseline expects exactly two classes: background and defect_region.")

    train_images = dataset_root / str(config["train"])
    val_images = dataset_root / str(config["val"])
    masks_root = dataset_root / str(config["masks_dir"])
    for path in (train_images, val_images, masks_root / "train", masks_root / "val"):
        if not path.is_dir():
            raise FileNotFoundError("Required semantic dataset folder is missing: {}".format(path))

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".yaml",
            prefix="forgeguard-semantic-resolved-",
            dir=dataset.parent,
            encoding="utf-8",
            delete=False,
        ) as temporary:
            yaml.safe_dump(config, temporary, sort_keys=False)
            temp_path = Path(temporary.name)

        print("ForgeGuard semantic training configuration")
        print("Dataset:", dataset_root)
        print("Weights:", args.weights)
        print("Device:", args.device)
        print("Image size:", args.imgsz)
        print("Batch size:", args.batch)
        print("Pixel class-weighting power (cls_pw):", args.cls_pw)
        print("Classes:", config["names"])
        print("Training images:", train_images)
        print("Validation images:", val_images)

        model = YOLO(args.weights)
        train_options = {
            "data": str(temp_path),
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "workers": args.workers,
            "device": args.device,
            "project": args.project,
            "name": args.name,
            "plots": True,
            "save": True,
            "patience": args.patience,
            "cls_pw": args.cls_pw,
            "deterministic": False,
            "cache": False,
        }
        model.train(**train_options)

        best = Path(model.trainer.best) if getattr(model, "trainer", None) else None
        print("\nForgeGuard semantic training finished.")
        print("Run directory:", Path(args.project).expanduser() / args.name)

        if best and best.is_file():
            print("Best semantic checkpoint:", best.resolve())
            print(
                "After validation and review, install it with:\n"
                "cp \"{}\" models/forgeguard-semantic-best.pt".format(best.resolve())
            )
        else:
            print("Training completed, but the best checkpoint path could not be resolved.")
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()


if __name__ == "__main__":
    main()
