"""Create category-specific PatchCore folders from the semantic VisA manifest.

PatchCore is trained only on normal training images. Validation folders
contain normal images, anomalous images, and matching pixel masks. The official
test split is not staged unless explicitly requested after model selection.
Files are symlinked where supported to avoid copying the VisA image archive.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


SPLITS = ("train", "val", "test")


def link_file(source: Path, destination: Path, copy_files: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    if copy_files:
        shutil.copy2(source, destination)
        return
    try:
        destination.symlink_to(source.resolve())
    except OSError:
        # Symlinks may be unavailable on some filesystems or permission setups.
        shutil.copy2(source, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare per-category normal-only PatchCore folders.")
    parser.add_argument("--dataset", default="api/datasets/forgeguard-semantic-data")
    parser.add_argument("--output", default="api/datasets/forgeguard-patchcore-data")
    parser.add_argument("--category", help="Prepare one category only; default prepares all 12.")
    parser.add_argument("--copy", action="store_true", help="Copy files instead of symlinking them.")
    parser.add_argument("--force", action="store_true", help="Remove and recreate the output directory.")
    parser.add_argument("--include-test", action="store_true", help="Stage the official test split only after model selection is frozen.")
    args = parser.parse_args()

    source_root = Path(args.dataset).expanduser().resolve()
    output_root = Path(args.output).expanduser().resolve()
    manifest_path = source_root / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError("Semantic dataset manifest not found: {}".format(manifest_path))

    if output_root.exists():
        if not args.force:
            raise FileExistsError(
                "Output already exists: {}. Use --force to recreate it.".format(output_root)
            )
        shutil.rmtree(output_root)

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    required = {"filename", "split", "category", "label"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("Manifest is empty or missing required columns: {}".format(sorted(required)))

    available = sorted({row["category"] for row in rows})
    if args.category and args.category not in available:
        raise ValueError("Unknown category {!r}. Available: {}".format(args.category, ", ".join(available)))
    categories = [args.category] if args.category else available
    splits = ("train", "val", "test") if args.include_test else ("train", "val")

    counts: dict[tuple[str, str, str], int] = {}
    for category in categories:
        category_rows = [row for row in rows if row["category"] == category]
        for split in splits:
            for label in ("normal", "anomaly"):
                count = sum(row["split"] == split and row["label"] == label for row in category_rows)
                counts[(category, split, label)] = count

        for row in category_rows:
            if row["split"] not in splits:
                continue
            split = row["split"]
            label = row["label"]
            if split not in SPLITS or label not in {"normal", "anomaly"}:
                raise ValueError("Unexpected split/label in manifest: {}".format(row))

            filename = row["filename"]
            image_source = source_root / "images" / split / filename
            if not image_source.is_file():
                raise FileNotFoundError(image_source)

            category_root = output_root / category
            if label == "normal":
                image_destination = category_root / split / "good" / filename
                link_file(image_source, image_destination, args.copy)
            else:
                image_destination = category_root / split / "bad" / filename
                link_file(image_source, image_destination, args.copy)

                mask_source = source_root / "masks" / split / (Path(filename).stem + ".png")
                if not mask_source.is_file():
                    raise FileNotFoundError(mask_source)
                mask_destination = (
                    category_root / split / "ground_truth" / (Path(filename).stem + ".png")
                )
                link_file(mask_source, mask_destination, args.copy)

    print("PatchCore folder preparation complete.")
    print("Output:", output_root)
    print("Categories:", len(categories))
    print("Storage mode:", "copy" if args.copy else "symlink (copy fallback if needed)")
    print("Splits staged:", ", ".join(splits))
    print()
    for category in categories:
        print(category)
        for split in splits:
            normal_count = counts[(category, split, "normal")]
            anomaly_count = counts[(category, split, "anomaly")]
            print("  {:<5} {:>5} normal | {:>5} anomaly".format(
                split, normal_count, anomaly_count
            ))
        train_anomalies = counts[(category, "train", "anomaly")]
        if train_anomalies:
            print("  WARNING: {} anomalous training rows exist in the manifest but are intentionally excluded.".format(
                train_anomalies
            ))
    print()
    print("PatchCore training folders contain normal samples only.")
    print("Validation contains normal/anomaly images with ground-truth masks.")
    if args.include_test:
        print("The official test split was explicitly staged after model selection was frozen.")
    else:
        print("The official test split was not staged or read. Use --include-test only after model selection is frozen.")


if __name__ == "__main__":
    main()
