"""Tests for restoring PatchCore checkpoints with their training configuration."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from patchcore_checkpoint_config import resolve_checkpoint_config


class PatchCoreCheckpointConfigTests(unittest.TestCase):
    def _checkpoint(self, root: Path, config: dict | None) -> Path:
        checkpoint_dir = root / "experiment" / "pcb2"
        checkpoint_dir.mkdir(parents=True)
        checkpoint = checkpoint_dir / "patchcore.ckpt"
        checkpoint.write_bytes(b"test placeholder")
        if config is not None:
            (checkpoint_dir / "experiment_config.json").write_text(
                json.dumps(config), encoding="utf-8"
            )
        return checkpoint

    def test_layer3_checkpoint_configuration_is_inferred(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = self._checkpoint(Path(temporary), {
                "category": "pcb2",
                "backbone": "wide_resnet50_2",
                "layers": ["layer3"],
                "coreset_sampling_ratio": 0.05,
                "num_neighbors": 9,
                "precision": "float32",
            })
            config = resolve_checkpoint_config(checkpoint)
            self.assertEqual(config["layers"], ["layer3"])
            self.assertEqual(config["coreset_sampling_ratio"], 0.05)
            self.assertEqual(config["num_neighbors"], 9)
            self.assertTrue(config["metadata_found"])

    def test_layer2_checkpoint_configuration_is_inferred(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = self._checkpoint(Path(temporary), {
                "layers": ["layer2"],
            })
            config = resolve_checkpoint_config(checkpoint)
            self.assertEqual(config["layers"], ["layer2"])

    def test_explicit_mismatched_layers_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = self._checkpoint(Path(temporary), {"layers": ["layer3"]})
            with self.assertRaisesRegex(ValueError, "do not match checkpoint metadata"):
                resolve_checkpoint_config(checkpoint, layers_override=["layer2", "layer3"])

    def test_explicit_matching_layers_are_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = self._checkpoint(Path(temporary), {"layers": ["layer2"]})
            config = resolve_checkpoint_config(checkpoint, layers_override=["layer2"])
            self.assertEqual(config["layers"], ["layer2"])

    def test_legacy_checkpoint_uses_historic_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = self._checkpoint(Path(temporary), None)
            config = resolve_checkpoint_config(checkpoint)
            self.assertEqual(config["layers"], ["layer2", "layer3"])
            self.assertEqual(config["coreset_sampling_ratio"], 0.05)
            self.assertEqual(config["num_neighbors"], 9)
            self.assertFalse(config["metadata_found"])

    def test_legacy_checkpoint_accepts_explicit_layer_override(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = self._checkpoint(Path(temporary), None)
            config = resolve_checkpoint_config(checkpoint, layers_override=["layer3"])
            self.assertEqual(config["layers"], ["layer3"])

    def test_saved_memory_bank_settings_are_respected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = self._checkpoint(Path(temporary), {
                "layers": ["layer2"],
                "coreset_sampling_ratio": 0.1,
                "num_neighbors": 5,
            })
            config = resolve_checkpoint_config(checkpoint)
            self.assertEqual(config["coreset_sampling_ratio"], 0.1)
            self.assertEqual(config["num_neighbors"], 5)

    def test_mismatched_memory_bank_settings_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = self._checkpoint(Path(temporary), {
                "layers": ["layer2"],
                "coreset_sampling_ratio": 0.1,
                "num_neighbors": 5,
            })
            with self.assertRaisesRegex(ValueError, "coreset ratio"):
                resolve_checkpoint_config(checkpoint, coreset_ratio_override=0.05)
            with self.assertRaisesRegex(ValueError, "neighbor count"):
                resolve_checkpoint_config(checkpoint, num_neighbors_override=9)

    def test_invalid_layer_order_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = self._checkpoint(Path(temporary), {
                "layers": ["layer3", "layer2"],
            })
            with self.assertRaisesRegex(ValueError, "invalid feature layers"):
                resolve_checkpoint_config(checkpoint)

    def test_unsupported_backbone_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = self._checkpoint(Path(temporary), {
                "backbone": "resnet18",
                "layers": ["layer2"],
            })
            with self.assertRaisesRegex(ValueError, "unsupported backbone"):
                resolve_checkpoint_config(checkpoint)


if __name__ == "__main__":
    unittest.main(verbosity=2)
