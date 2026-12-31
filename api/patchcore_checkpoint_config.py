"""Resolve PatchCore architecture parameters from checkpoint-adjacent metadata.

Training writes experiment_config.json beside the checkpoint. Diagnostics use
that metadata to instantiate exactly the same feature extractor and memory bank
configuration before Lightning restores checkpoint state.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


DEFAULT_CONFIG: dict[str, Any] = {
    "backbone": "wide_resnet50_2",
    "layers": ["layer2", "layer3"],
    "coreset_sampling_ratio": 0.05,
    "num_neighbors": 9,
    "precision": "float32",
}

_ALLOWED_LAYERS = ("layer1", "layer2", "layer3", "layer4")


def resolve_checkpoint_config(
    checkpoint: str | Path,
    *,
    layers_override: list[str] | None = None,
    coreset_ratio_override: float | None = None,
    num_neighbors_override: int | None = None,
) -> dict[str, Any]:
    """Load adjacent experiment metadata and return validated model settings.

    Explicit overrides are accepted for legacy checkpoints without metadata.
    For checkpoints with metadata, overrides must exactly match the saved
    architecture/memory-bank settings to prevent accidental state-dict mismatch.
    """
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    metadata_path = checkpoint_path.parent / "experiment_config.json"
    metadata_found = metadata_path.is_file()

    config = dict(DEFAULT_CONFIG)
    if metadata_found:
        try:
            loaded = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Could not parse checkpoint experiment config {}: {}".format(metadata_path, exc)
            ) from exc
        if not isinstance(loaded, dict):
            raise ValueError(
                "Checkpoint experiment_config.json must contain a JSON object: {}".format(metadata_path)
            )
        config.update(loaded)

    backbone = config.get("backbone", DEFAULT_CONFIG["backbone"])
    if backbone != "wide_resnet50_2":
        raise ValueError(
            "Checkpoint metadata specifies unsupported backbone {!r}; "
            "this diagnostic currently supports 'wide_resnet50_2'.".format(backbone)
        )

    saved_layers = config.get("layers", DEFAULT_CONFIG["layers"])
    if not isinstance(saved_layers, (list, tuple)) or not saved_layers:
        raise ValueError("Checkpoint metadata 'layers' must be a non-empty list.")
    saved_layers = list(saved_layers)
    if (
        any(layer not in _ALLOWED_LAYERS for layer in saved_layers)
        or len(set(saved_layers)) != len(saved_layers)
        or saved_layers != sorted(saved_layers, key=_ALLOWED_LAYERS.index)
    ):
        raise ValueError(
            "Checkpoint metadata contains invalid feature layers: {!r}".format(saved_layers)
        )

    selected_layers = list(layers_override) if layers_override is not None else saved_layers
    if metadata_found and layers_override is not None and selected_layers != saved_layers:
        raise ValueError(
            "Requested feature layers {} do not match checkpoint metadata {}. "
            "Use the matching checkpoint or retrain with the requested layers.".format(
                selected_layers, saved_layers
            )
        )
    if (
        not selected_layers
        or any(layer not in _ALLOWED_LAYERS for layer in selected_layers)
        or len(set(selected_layers)) != len(selected_layers)
        or selected_layers != sorted(selected_layers, key=_ALLOWED_LAYERS.index)
    ):
        raise ValueError("Feature layers must be unique valid layers in ascending order.")

    saved_ratio = float(config.get("coreset_sampling_ratio", DEFAULT_CONFIG["coreset_sampling_ratio"]))
    saved_neighbors = int(config.get("num_neighbors", DEFAULT_CONFIG["num_neighbors"]))
    ratio = saved_ratio if coreset_ratio_override is None else float(coreset_ratio_override)
    neighbors = saved_neighbors if num_neighbors_override is None else int(num_neighbors_override)

    if metadata_found and coreset_ratio_override is not None and not math.isclose(
        ratio, saved_ratio, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError("Requested coreset ratio does not match checkpoint experiment_config.json.")
    if metadata_found and num_neighbors_override is not None and neighbors != saved_neighbors:
        raise ValueError("Requested neighbor count does not match checkpoint experiment_config.json.")
    if not math.isfinite(ratio) or not 0.001 <= ratio <= 1.0:
        raise ValueError("Checkpoint coreset sampling ratio must be between 0.001 and 1.0.")
    if neighbors < 1:
        raise ValueError("Checkpoint num_neighbors must be positive.")

    precision = config.get("precision", DEFAULT_CONFIG["precision"])
    if precision != "float32":
        raise ValueError(
            "Checkpoint metadata specifies precision {!r}; this diagnostic currently supports float32.".format(
                precision
            )
        )

    return {
        "metadata_found": metadata_found,
        "metadata_path": str(metadata_path) if metadata_found else None,
        "backbone": backbone,
        "layers": selected_layers,
        "coreset_sampling_ratio": ratio,
        "num_neighbors": neighbors,
        "precision": precision,
        "category": config.get("category"),
        "seed": config.get("seed"),
        "raw_metadata": config,
    }
