"""Tests for the per-anomaly normal-only calibration review exporter."""

from __future__ import annotations

import unittest

from report_patchcore_normal_calibration import (
    flatten_anomaly_cases,
    markdown_report,
)


class CalibrationReviewTests(unittest.TestCase):
    def test_case_metrics_are_aggregated_across_folds(self) -> None:
        report = {
            "fold_results": [
                {
                    "fold": 0,
                    "path": "grabcut_foreground",
                    "target_normal_pixel_fpr": 0.01,
                    "threshold_from_normal_only": 0.3,
                    "anomaly_per_image": [{
                        "filename": "pcb2_bad.jpg",
                        "gt_pixels": 100,
                        "gt_retained_by_mask": 95,
                        "gt_mask_coverage": 0.95,
                        "tp": 50,
                        "fp": 20,
                        "fn": 50,
                        "pixel_recall": 0.5,
                        "pixel_f1": 0.5882,
                    }],
                },
                {
                    "fold": 1,
                    "path": "grabcut_foreground",
                    "target_normal_pixel_fpr": 0.01,
                    "threshold_from_normal_only": 0.4,
                    "anomaly_per_image": [{
                        "filename": "pcb2_bad.jpg",
                        "gt_pixels": 100,
                        "gt_retained_by_mask": 90,
                        "gt_mask_coverage": 0.9,
                        "tp": 75,
                        "fp": 25,
                        "fn": 25,
                        "pixel_recall": 0.75,
                        "pixel_f1": 0.75,
                    }],
                },
            ],
        }
        rows = flatten_anomaly_cases(report)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["folds_evaluated"], 2)
        self.assertEqual(row["pixel_recall_mean"], 0.625)
        self.assertEqual(row["pixel_recall_min"], 0.5)
        self.assertEqual(row["pixel_recall_max"], 0.75)
        self.assertEqual(row["threshold_from_normal_only_mean"], 0.35)

    def test_missing_per_anomaly_fold_results_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            flatten_anomaly_cases({"fold_results": []})

    def test_report_separates_anomaly_and_combined_precision(self) -> None:
        report = {
            "summary": [{
                "path": "rectangular_roi",
                "target_normal_pixel_fpr": 0.0025,
                "held_out_normal_pixel_fpr_within_mask_mean": 0.0011,
                "held_out_normal_image_false_alarm_rate_mean": 0.1,
                "anomaly_pixel_precision_mean": 0.04,
                "anomaly_pixel_recall_micro_mean": 0.8,
                "anomaly_pixel_f1_micro_mean": 0.075,
                "combined_pixel_precision_mean": 0.02,
                "combined_pixel_recall_mean": 0.8,
                "combined_pixel_f1_mean": 0.039,
            }],
        }
        cases = [{
            "path": "rectangular_roi",
            "target_normal_pixel_fpr": 0.001,
            "filename": "pcb2_bad.jpg",
            "pixel_recall_mean": 0.8,
            "pixel_recall_min": 0.7,
            "pixel_recall_max": 0.9,
            "pixel_f1_mean": 0.075,
            "gt_mask_coverage_mean": 1.0,
        }]
        markdown = markdown_report(report, cases)
        self.assertIn("Anomaly P / R / F1", markdown)
        self.assertIn("Combined P / R / F1", markdown)
        self.assertIn("0.250%", markdown)
        self.assertIn("exclude held-out normal-image false positives", markdown)
        self.assertIn("0.0200", markdown)


if __name__ == "__main__":
    unittest.main(verbosity=2)
