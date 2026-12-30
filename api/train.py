"""Train the ForgeGuard multi-category defect detector.

Dataset images must cover every component profile that the detector is expected
to inspect. YOLO-format labels contain one defect bounding box per line.
"""

from __future__ import annotations

import argparse
from pathlib import Path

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

    model = YOLO(args.weights)
    train_options = {
        "data": str(dataset),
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
    metrics = model.val(data=str(dataset), imgsz=args.imgsz)
    best = Path(model.trainer.best) if getattr(model, "trainer", None) else None

    print("\nForgeGuard training finished.")
    print(f"Dataset: {dataset}")
    print(f"Validation metrics: {metrics.results_dict}")
    if best and best.is_file():
        print(f"Best checkpoint: {best.resolve()}")
        print("Copy the validated checkpoint to models/forgeguard-best.pt for the API.")
    else:
        print("Training completed, but the best checkpoint path could not be resolved.")


if __name__ == "__main__":
    main()
