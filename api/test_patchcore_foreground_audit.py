"""Unit tests for the focused PatchCore foreground boundary audit."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from inspect_patchcore_foreground_case import (
    bbox_from_mask,
    bbox_gap,
    bbox_iou,
    compare_masks,
    detect_asymmetric_blue_roi,
    load_binary_mask,
)


class ForegroundBoundaryAuditTests(unittest.TestCase):
    def test_bbox_uses_exclusive_xyxy_coordinates(self) -> None:
        mask = np.zeros((10, 12), dtype=bool)
        mask[2:6, 3:9] = True

        self.assertEqual(bbox_from_mask(mask), (3, 2, 9, 6))
        self.assertIsNone(bbox_from_mask(np.zeros_like(mask)))

    def test_bbox_overlap_and_gap(self) -> None:
        self.assertAlmostEqual(bbox_iou((0, 0, 10, 10), (5, 5, 15, 15)), 25 / 175)
        self.assertEqual(bbox_gap((0, 0, 5, 5), (8, 9, 12, 15)), 5.0)
        self.assertEqual(bbox_gap((0, 0, 10, 10), (5, 5, 15, 15)), 0.0)

    def test_compare_masks_reports_coverage_and_excluded_pixels(self) -> None:
        truth = np.zeros((20, 20), dtype=bool)
        truth[5:10, 5:10] = True
        foreground = np.zeros_like(truth)
        foreground[5:10, 5:8] = True

        row = compare_masks(
            truth,
            foreground,
            {
                "source_size": [20, 20],
                "target_size": [20, 20],
                "size_match": True,
                "resized_to_image": False,
                "aspect_ratio_relative_difference": 0.0,
                "aspect_ratio_warning": False,
            },
            "7",
        )

        self.assertEqual(row["gt_pixels"], 25)
        self.assertEqual(row["gt_inside_foreground_pixels"], 15)
        self.assertEqual(row["gt_outside_foreground_pixels"], 10)
        self.assertAlmostEqual(row["gt_foreground_coverage"], 0.60)
        self.assertFalse(row["resized_to_image"])

    def test_asymmetric_roi_captures_annotation_above_raw_blue_board(self) -> None:
        image = Image.new("RGB", (400, 260), (70, 70, 70))
        pixels = image.load()
        # Synthetic blue board: x=[100,300), y=[100,180).
        for y in range(100, 180):
            for x in range(100, 300):
                pixels[x, y] = (25, 95, 165)

        roi, raw_bbox, roi_bbox, blue_fraction, valid = detect_asymmetric_blue_roi(image)
        self.assertTrue(valid)
        self.assertIsNotNone(raw_bbox)
        self.assertIsNotNone(roi_bbox)

        # This hypothetical annotation is above the blue substrate but inside
        # the configured 40%-top asymmetric padding. It is not used to build ROI.
        truth = np.zeros((260, 400), dtype=bool)
        truth[75:85, 150:170] = True

        self.assertEqual(int(np.logical_and(truth, roi).sum()), int(truth.sum()))
        raw_box_mask = np.zeros_like(truth)
        raw_box_mask[raw_bbox[1]:raw_bbox[3], raw_bbox[0]:raw_bbox[2]] = True
        self.assertEqual(int(np.logical_and(truth, raw_box_mask).sum()), 0)
        self.assertGreater(blue_fraction, 0.0)

    def test_mask_loader_records_nearest_neighbor_resize(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.png"
            image = Image.new("L", (8, 8), 0)
            image.paste(255, (2, 2, 6, 6))
            image.save(path)

            mask, geometry = load_binary_mask(path, (16, 16))

        self.assertEqual(mask.shape, (16, 16))
        self.assertFalse(geometry["size_match"])
        self.assertTrue(geometry["resized_to_image"])
        self.assertFalse(geometry["aspect_ratio_warning"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
