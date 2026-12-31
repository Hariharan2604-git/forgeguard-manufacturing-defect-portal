"""Small deterministic tests for the image-only PCB foreground mask."""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image, ImageDraw

from pcb_foreground import detect_pcb_foreground


class PcbForegroundTests(unittest.TestCase):
    def test_full_frame_roi_fails_open(self) -> None:
        image = Image.new("RGB", (160, 120), (90, 90, 90))
        roi = np.ones((120, 160), dtype=bool)

        mask, stats = detect_pcb_foreground(image, roi)

        self.assertTrue(np.array_equal(mask, roi))
        self.assertFalse(stats["valid"])
        self.assertTrue(stats["fallback"])
        self.assertEqual(stats["fallback_reason"], "empty_or_full_frame_roi")

    def test_no_blue_seeds_fails_open(self) -> None:
        image = Image.new("RGB", (160, 120), (90, 90, 90))
        roi = np.zeros((120, 160), dtype=bool)
        roi[20:100, 20:140] = True

        mask, stats = detect_pcb_foreground(image, roi)

        self.assertTrue(np.array_equal(mask, roi))
        self.assertFalse(stats["valid"])
        self.assertTrue(stats["fallback"])
        self.assertEqual(stats["fallback_reason"], "insufficient_blue_foreground_seeds")

    def test_synthetic_board_mask_is_constrained_and_fail_safe(self) -> None:
        width, height = 320, 240
        rng = np.random.default_rng(17)
        background = np.clip(
            rng.normal(loc=105, scale=7, size=(height, width, 3)),
            0,
            255,
        ).astype(np.uint8)
        image = Image.fromarray(background, mode="RGB")
        draw = ImageDraw.Draw(image)

        # Blue PCB substrate and a few non-blue component finishes.
        draw.rectangle((64, 78, 256, 174), fill=(25, 98, 166))
        draw.rectangle((95, 105, 125, 145), fill=(25, 25, 28))
        draw.rectangle((145, 103, 190, 145), fill=(30, 30, 34))
        draw.rectangle((205, 105, 235, 145), fill=(190, 195, 200))
        # Protruding header pins above the substrate.
        for x in (138, 151, 164, 177):
            draw.rectangle((x, 43, x + 3, 80), fill=(185, 185, 180))

        roi = np.zeros((height, width), dtype=bool)
        roi[35:190, 45:275] = True

        mask, stats = detect_pcb_foreground(
            image,
            roi,
            max_dimension=320,
            grabcut_iterations=3,
            dilation_px=5,
        )

        self.assertEqual(mask.shape, (height, width))
        self.assertTrue(np.all(~mask | roi), "foreground mask must never exceed the ROI")
        self.assertGreater(stats["blue_seed_pixels"], 0)

        if stats["valid"]:
            self.assertFalse(stats["fallback"])
            self.assertGreaterEqual(stats["blue_seed_retention"], 0.95)
            self.assertLess(stats["foreground_area_fraction"], roi.mean())
        else:
            # An uncertain segmentation must return the conservative ROI.
            self.assertTrue(stats["fallback"])
            self.assertTrue(np.array_equal(mask, roi))


if __name__ == "__main__":
    unittest.main(verbosity=2)
