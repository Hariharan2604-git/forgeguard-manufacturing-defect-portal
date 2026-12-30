"""Train the ForgeGuard multi-category defect detector.

Dataset images must cover every component profile that the detector is expected
to inspect. YOLO-format labels contain one defect bounding box per line.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import yaml
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ForgeGuard Vision detector")
    parser.add_argument(
        "--data",
        default="api/datasets/forgeguard.yaml",
        help="Path to the ForgeGuard YOLO dataset YAML.",
    )
    parser.add_argument("--weights", default="yolo26n.pt", help="Pretrained YOLO detection checkpoint.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None, help="cpu, mps, 0, or another Ultralytics device selector.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", default="runs/forgeguard")
    parser.add_argument("--name", default="multi-category-defects")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = Path(args.data).expanduser().resolve()
    if not dataset.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {dataset}")

    if args.epochs < 1 or args.imgsz < 64 or args.batch < 1:
        raise ValueError("epochs, imgsz, and batch must be positive (imgsz must be at least 64).")

    with dataset.open("r", encoding="utf-8") as stream:
        data_config = yaml.safe_load(stream) or {}

    # Resolve the dataset root relative to this YAML file for predictable local runs.
    configured_root = Path(str(data_config.get("path", "./forgeguard-data"))).expanduser()
    if not configured_root.is_absolute():
        configured_root = (dataset.parent / configured_root).resolve()
    data_config["path"] = str(configured_root)

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".yaml",
            prefix="forgeguard-resolved-",
            dir=dataset.parent,
            encoding="utf-8",
            delete=False,
        ) as temporary:
            yaml.safe_dump(data_config, temporary, sort_keys=False)
            temp_path = Path(temporary.name)

        model = YOLO(args.weights)
        train_options = {
            "data": str(temp_path),
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "workers": args.workers,
            "project": args.project,
            "name": args.name,
            "plots": True,
            "save": True,
            "patience": 20,
        }
        if args.device:
            train_options["device"] = args.device

        model.train(**train_options)
        metrics = model.val(data=str(temp_path), imgsz=args.imgsz)
        best = Path(model.trainer.best) if getattr(model, "trainer", None) else None

        print("\nForgeGuard training finished.")
        print(f"Dataset: {configured_root}")
        print(f"Validation metrics: {metrics.results_dict}")
        if best and best.is_file():
            print(f"Best checkpoint: {best.resolve()}")
            print("Copy the validated checkpoint to models/forgeguard-best.pt for the API.")
        else:
            print("Training completed, but the best checkpoint path could not be resolved.")
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()


if __name__ == "__main__":
    main()
