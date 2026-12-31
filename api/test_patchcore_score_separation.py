"""Unit tests for the PatchCore score-separation reporting utility."""

from __future__ import annotations

import unittest

from analyze_patchcore_score_separation import (
    build_report,
    image_score_auc,
    markdown_report,
    percentile,
)


class ScoreSeparationTests(unittest.TestCase):
    def test_percentile_interpolates(self) -> None:
        self.assertEqual(percentile([1.0, 2.0, 3.0, 4.0], 50), 2.5)

    def test_image_auc_handles_ties(self) -> None:
        self.assertEqual(image_score_auc([0.1, 0.2], [0.2, 0.3]), 0.875)

    def test_build_report_checks_expected_validation_counts(self) -> None:
        scores = [
            {"filename": "normal1.jpg", "label": "normal", "image_score": "0.1",
             "non_gt_roi_score_p95": "0.3", "non_gt_roi_score_p99": "0.4"},
            {"filename": "normal2.jpg", "label": "normal", "image_score": "0.2",
             "non_gt_roi_score_p95": "0.4", "non_gt_roi_score_p99": "0.5"},
            {"filename": "bad1.jpg", "label": "anomaly", "image_score": "0.8",
             "gt_pixels": "10", "gt_score_median": "0.7", "gt_score_p90": "0.9",
             "gt_score_p95": "0.95", "gt_score_p99": "0.98", "gt_score_max": "0.99",
             "non_gt_roi_score_p95": "0.5", "non_gt_roi_score_p99": "0.6",
             "gt_fraction_above_non_gt_p95": "0.9",
             "gt_fraction_above_non_gt_p99": "0.8"},
            {"filename": "bad2.jpg", "label": "anomaly", "image_score": "0.6",
             "gt_pixels": "5", "gt_score_median": "0.4", "gt_score_p90": "0.6",
             "gt_score_p95": "0.7", "gt_score_p99": "0.75", "gt_score_max": "0.8",
             "non_gt_roi_score_p95": "0.55", "non_gt_roi_score_p99": "0.65",
             "gt_fraction_above_non_gt_p95": "0.3",
             "gt_fraction_above_non_gt_p99": "0.2"},
        ]
        predictions = [
            {"filename": "normal1.jpg", "default_roi_fp": "20", "default_foreground_fp": "10"},
            {"filename": "normal2.jpg", "default_roi_fp": "5", "default_foreground_fp": "2"},
            {"filename": "bad1.jpg", "default_roi_tp": "8", "default_roi_fp": "12",
             "default_roi_fn": "2", "default_foreground_tp": "7",
             "default_foreground_fp": "8", "default_foreground_fn": "3"},
            {"filename": "bad2.jpg", "default_roi_tp": "2", "default_roi_fp": "9",
             "default_roi_fn": "3", "default_foreground_tp": "1",
             "default_foreground_fp": "6", "default_foreground_fn": "4"},
        ]

        report = build_report(
            scores,
            predictions,
            expected_images=4,
            expected_normal=2,
            expected_anomaly=2,
        )

        self.assertEqual(report["images"], 4)
        self.assertEqual(report["image_score_separation"]["image_level_auc_from_saved_image_scores"], 1.0)
        self.assertEqual(
            report["anomalies_weakest_score_separation_first"][0]["filename"],
            "bad2.jpg",
        )
        self.assertEqual(
            report["normal_images_highest_roi_false_positive_count_first"][0]["filename"],
            "normal1.jpg",
        )
        md = markdown_report(report)
        self.assertIn("median 0.60000, minimum 0.30000", md)
        self.assertNotIn("minimum {}", md)

    def test_build_report_rejects_wrong_image_count(self) -> None:
        with self.assertRaises(ValueError):
            build_report(
                [{"filename": "n.jpg", "label": "normal", "image_score": "0.1"}],
                [],
                expected_images=2,
                expected_normal=1,
                expected_anomaly=1,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
