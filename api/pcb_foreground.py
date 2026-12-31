"""Image-only foreground segmentation utilities for PCB inspection.

The segmentation is seeded by blue PCB pixels and constrained by an
image-derived rectangular ROI. Validation masks are deliberately not accepted
by this module, preventing ground-truth leakage into foreground construction.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image


def detect_pcb_foreground(
    original: Image.Image,
    roi_mask: np.ndarray,
    *,
    hue_min: int = 125,
    hue_max: int = 195,
    min_saturation: int = 55,
    min_value: int = 35,
    max_dimension: int = 640,
    grabcut_iterations: int = 5,
    dilation_px: int = 7,
    min_seed_retention: float = 0.95,
    min_area_fraction: float = 0.04,
    max_area_fraction: float = 0.80,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return a conservative PCB foreground mask and image-only diagnostics.

    OpenCV GrabCut uses the image-derived ROI as a probable-foreground region,
    its outer ring and pixels outside the ROI as background, and blue HSV pixels
    as sure-foreground seeds. The returned mask is always constrained to the
    ROI. If segmentation fails a safety check, the function returns the
    rectangular ROI unchanged (rather than risk excluding a real defect).

    Ground-truth masks and anomaly scores are not inputs to this function.
    """
    if roi_mask.ndim != 2:
        raise ValueError("roi_mask must be a 2D boolean array")
    if roi_mask.shape != (original.height, original.width):
        raise ValueError("roi_mask dimensions must match the original image")
    if not (0 <= hue_min <= hue_max <= 255):
        raise ValueError("hue bounds must satisfy 0 <= min <= max <= 255")
    if not (0 <= min_saturation <= 255 and 0 <= min_value <= 255):
        raise ValueError("saturation/value thresholds must be between 0 and 255")
    if max_dimension < 128:
        raise ValueError("max_dimension must be at least 128")
    if grabcut_iterations < 1:
        raise ValueError("grabcut_iterations must be positive")
    if dilation_px < 0:
        raise ValueError("dilation_px cannot be negative")

    roi = roi_mask.astype(bool, copy=False)
    roi_area = float(roi.mean())
    fallback = roi.copy()

    stats: dict[str, Any] = {
        "valid": False,
        "method": "opencv_grabcut_blue_seeded",
        "fallback": True,
        "fallback_reason": None,
        "roi_area_fraction": roi_area,
        "foreground_area_fraction": roi_area,
        "foreground_fraction_of_roi": 1.0,
        "blue_seed_pixels": 0,
        "blue_seed_retention": 0.0,
        "iterations": int(grabcut_iterations),
        "max_dimension": int(max_dimension),
        "dilation_px": int(dilation_px),
    }

    if not roi.any() or roi.all():
        stats["fallback_reason"] = "empty_or_full_frame_roi"
        return fallback, stats

    rgb = np.asarray(original.convert("RGB"), dtype=np.uint8)
    pil_hsv = np.asarray(original.convert("HSV"), dtype=np.uint8)
    blue_full = (
        (pil_hsv[:, :, 0] >= hue_min)
        & (pil_hsv[:, :, 0] <= hue_max)
        & (pil_hsv[:, :, 1] >= min_saturation)
        & (pil_hsv[:, :, 2] >= min_value)
    )
    full_seed_count = int(np.logical_and(blue_full, roi).sum())
    if full_seed_count < 32:
        stats["blue_seed_pixels"] = full_seed_count
        stats["fallback_reason"] = "insufficient_blue_foreground_seeds"
        return fallback, stats

    try:
        import cv2
    except ImportError:
        stats["blue_seed_pixels"] = full_seed_count
        stats["fallback_reason"] = "opencv_not_installed"
        return fallback, stats

    try:
        height, width = roi.shape
        scale = min(1.0, max_dimension / float(max(height, width)))
        small_width = max(1, int(round(width * scale)))
        small_height = max(1, int(round(height * scale)))

        if (small_width, small_height) != (width, height):
            small_rgb = cv2.resize(rgb, (small_width, small_height), interpolation=cv2.INTER_AREA)
            small_roi = cv2.resize(
                roi.astype(np.uint8),
                (small_width, small_height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            blue_seed = cv2.resize(
                blue_full.astype(np.uint8),
                (small_width, small_height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        else:
            small_rgb = rgb
            small_roi = roi.copy()
            blue_seed = blue_full.copy()

        blue_seed &= small_roi
        seed_count = int(blue_seed.sum())
        stats["blue_seed_pixels"] = seed_count
        if seed_count < 32:
            stats["fallback_reason"] = "insufficient_blue_foreground_seeds"
            return fallback, stats

        # GrabCut labels: outside ROI is sure background; ROI interior is
        # probable foreground; a thin ROI perimeter is probable background.
        grab_mask = np.full(
            (small_height, small_width), cv2.GC_BGD, dtype=np.uint8
        )
        grab_mask[small_roi] = cv2.GC_PR_FGD

        ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        roi_eroded = cv2.erode(
            small_roi.astype(np.uint8), ring_kernel, iterations=1
        ).astype(bool)
        roi_ring = small_roi & ~roi_eroded
        grab_mask[roi_ring] = cv2.GC_PR_BGD
        grab_mask[blue_seed] = cv2.GC_FGD

        # Vivid non-blue component finishes remain probable foreground rather
        # than sure foreground; the blue substrate remains the hard seed.
        hsv_small = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2HSV)
        vivid_components = (
            (hsv_small[:, :, 1] >= max(95, min_saturation))
            & (hsv_small[:, :, 2] >= max(35, min_value))
            & small_roi
        )
        grab_mask[vivid_components & ~roi_ring & ~blue_seed] = cv2.GC_PR_FGD

        background_model = np.zeros((1, 65), dtype=np.float64)
        foreground_model = np.zeros((1, 65), dtype=np.float64)
        cv2.grabCut(
            cv2.cvtColor(small_rgb, cv2.COLOR_RGB2BGR),
            grab_mask,
            None,
            background_model,
            foreground_model,
            grabcut_iterations,
            cv2.GC_INIT_WITH_MASK,
        )

        candidate = (
            (grab_mask == cv2.GC_FGD) | (grab_mask == cv2.GC_PR_FGD)
        ) & small_roi

        # Close small gaps between the board substrate, pads, and attached
        # components. Then retain components connected to blue-board seeds.
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        candidate = cv2.morphologyEx(
            candidate.astype(np.uint8), cv2.MORPH_CLOSE, close_kernel
        )

        component_count, component_labels, component_stats, _ = (
            cv2.connectedComponentsWithStats(candidate, connectivity=8)
        )
        if component_count <= 1:
            stats["fallback_reason"] = "grabcut_returned_no_foreground_component"
            return fallback, stats

        seed_labels = component_labels[blue_seed]
        seed_counts = np.bincount(seed_labels, minlength=component_count)
        seed_counts[0] = 0
        selected = np.flatnonzero(seed_counts > 0)
        if selected.size == 0:
            stats["fallback_reason"] = "no_component_contains_blue_seed"
            return fallback, stats

        cleaned = np.isin(component_labels, selected)
        radius = max(0, int(round(dilation_px * scale)))
        if radius:
            kernel_size = radius * 2 + 1
            dilation_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
            )
            cleaned = cv2.dilate(
                cleaned.astype(np.uint8), dilation_kernel, iterations=1
            ).astype(bool)
        cleaned &= small_roi

        retained_seeds = int(np.logical_and(cleaned, blue_seed).sum())
        seed_retention = retained_seeds / float(seed_count)
        foreground_area_small = float(cleaned.mean())
        foreground_in_roi = (
            float(np.logical_and(cleaned, small_roi).sum())
            / float(max(int(small_roi.sum()), 1))
        )

        stats.update({
            "blue_seed_retention": seed_retention,
            "foreground_fraction_of_roi": foreground_in_roi,
            "foreground_area_fraction": foreground_area_small,
        })

        if seed_retention < min_seed_retention:
            stats["fallback_reason"] = "blue_seed_retention_below_safety_threshold"
            return fallback, stats
        if foreground_area_small < min_area_fraction or foreground_area_small > max_area_fraction:
            stats["fallback_reason"] = "foreground_area_outside_safety_bounds"
            return fallback, stats
        if foreground_in_roi < 0.15 or foreground_in_roi > 0.98:
            stats["fallback_reason"] = "foreground_fraction_of_roi_implausible"
            return fallback, stats

        if (small_width, small_height) != (width, height):
            full_mask = cv2.resize(
                cleaned.astype(np.uint8),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        else:
            full_mask = cleaned.astype(bool)

        full_mask &= roi
        full_seed_count = int(np.logical_and(blue_full, roi).sum())
        full_seed_retention = (
            float(np.logical_and(full_mask, blue_full).sum()) / full_seed_count
            if full_seed_count else 0.0
        )
        if full_seed_retention < min_seed_retention:
            stats["fallback_reason"] = "full_resolution_blue_seed_retention_below_safety_threshold"
            return fallback, stats

        stats.update({
            "valid": True,
            "fallback": False,
            "fallback_reason": None,
            "foreground_area_fraction": float(full_mask.mean()),
            "foreground_fraction_of_roi": float(full_mask.sum() / max(int(roi.sum()), 1)),
            "blue_seed_retention": full_seed_retention,
        })
        return full_mask, stats

    except Exception as exc:  # Fail open: never silently shrink the ROI.
        stats["fallback_reason"] = "grabcut_error: {}".format(type(exc).__name__)
        return fallback, stats
