"""Unit tests for the 99-image foreground expansion audit."""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from audit_patchcore_foreground_expansion import (
    detect_asymmetric_blue_roi,
    expand_mask,
)


class ForegroundExpansionTests(unittest.TestCase):
    def test_zero_expansion_only_constrains_to_roi(self) -> None:
        mask = np.zeros((12, 12), dtype=bool)
        mask[2:5, 2:5] = True
        roi = np.zeros_like(mask)
        roi[3:10, 3:10] = True

        result = expand_mask(mask, 0, roi)

        self.assertEqual(int(result.sum()), 4)
        self.assertTrue(np.all(~result | roi))

    def test_expansion_recovers_nearby_pixels_but_never_exceeds_roi(self) -> None:
        mask = np.zeros((20, 20), dtype=bool)
        mask[8:10, 8:10] = True
        roi = np.zeros_like(mask)
        roi[5:15, 5:15] = True

        result = expand_mask(mask, 2, roi)

        self.assertGreater(int(result.sum()), int(mask.sum()))
        self.assertTrue(np.all(~result | roi))
        self.assertTrue(result[7:11, 7:11].all())

    def test_expansion_is_monotonic_with_radius(self) -> None:
        mask = np.zeros((30, 30), dtype=bool)
        mask[14:16, 14:16] = True
        roi = np.ones_like(mask)

        small = expand_mask(mask, 2, roi)
        large = expand_mask(mask, 5, roi)

        self.assertTrue(np.all(~small | large))
        self.assertGreater(int(large.sum()), int(small.sum()))

    def test_asymmetric_roi_preserves_top_extension_without_gt_input(self) -> None:
        image = Image.new("RGB", (400, 260), (70, 70, 70))
        pixels = image.load()
        for y in range(100, 180):
            for x in range(100, 300):
                pixels[x, y] = (25, 95, 165)

        roi, raw_bbox, roi_valid, blue_fraction = detect_asymmetric_blue_roi(image)

        self.assertTrue(roi_valid)
        self.assertIsNotNone(raw_bbox)
        self.assertGreater(blue_fraction, 0.0)
        # The ROI is image-derived; this coordinate is only asserted after ROI creation.
        self.assertTrue(roi[80, 150])
        self.assertFalse(roi[40, 150])


if __name__ == "__main__":
    unittest.main(verbosity=2)
