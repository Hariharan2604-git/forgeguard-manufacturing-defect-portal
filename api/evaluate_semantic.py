"""Evaluate a frozen ForgeGuard semantic model on the held-out VisA test split."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import yaml
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ForgeGuard semantic model on held-out test data.")
    parser.add_argument("--model", default="models/forgeguard-semantic-best.pt")
    parser.add_argument("--data", default="api/datasets/forgeguard-semantic.yaml")
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    model_path = Path(args.model).expanduser().resolve()
    dataset_path = Path(args.data).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError("Model checkpoint not found: {}".format(model_path))
    if not dataset_path.is_file():
        raise FileNotFoundError("Dataset YAML not found: {}".format(dataset_path))

    with dataset_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    root = Path(str(config.get("path", "./forgeguard-semantic-data"))).expanduser()
    if not root.is_absolute():
        root = (dataset_path.parent / root).resolve()
    config["path"] = str(root)

    test_images = root / str(config.get("test", "images/test"))
    test_masks = root / str(config.get("masks_dir", "masks")) / "test"
    if not test_images.is_dir() or not test_masks.is_dir():
        raise FileNotFoundError("The held-out test image/mask folders are missing.")

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".yaml",
            prefix="forgeguard-semantic-test-",
            dir=dataset_path.parent,
            encoding="utf-8",
            delete=False,
        ) as temporary:
            yaml.safe_dump(config, temporary, sort_keys=False)
            temp_path = Path(temporary.name)

        model = YOLO(str(model_path))
        metrics = model.val(
            data=str(temp_path),
            split="test",
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            plots=True,
            save_json=True,
        )
        print("ForgeGuard held-out test evaluation complete.")
        print("Model:", model_path)
        print("mIoU:", getattr(metrics, "miou", "not exposed by this Ultralytics build"))
        print("Pixel accuracy:", getattr(metrics, "pixel_accuracy", "not exposed by this Ultralytics build"))
        print("Full metrics:", getattr(metrics, "results_dict", {}))
        print("Do not tune thresholds on this held-out test split.")
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()


if __name__ == "__main__":
    main()
