"""Unit tests for normal-only cross-validated PatchCore threshold calibration."""

from __future__ import annotations

import unittest

import numpy as np

from patchcore_normal_calibration import (
    PATHS,
    run_normal_only_calibration,
    sample_normal_scores,
    split_normal_folds,
)


def make_record(filename: str, label: str, offset: float = 0.0) -> dict:
    scores = (np.arange(100, dtype=np.float32).reshape(10, 10) / 100.0) + offset
    truth = np.zeros((10, 10), dtype=bool)
    if label == "anomaly":
        truth[3:5, 3:5] = True
    roi = np.ones((10, 10), dtype=bool)
    foreground = np.zeros((10, 10), dtype=bool)
    foreground[1:9, 1:9] = True
    return {
        "filename": filename,
        "label": label,
        "anomaly_map_native": scores,
        "truth": truth,
        "roi_mask": roi,
        "foreground_mask": foreground,
    }


class NormalCalibrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.normals = [make_record("normal_{:02d}.jpg".format(i), "normal") for i in range(10)]
        self.anomalies = [
            make_record("anomaly_{:02d}.jpg".format(i), "anomaly", offset=0.1)
            for i in range(2)
        ]

    def test_folds_partition_normals_without_overlap(self) -> None:
        folds = split_normal_folds(self.normals, folds=5, seed=42)
        held_out = [row["filename"] for _, validation in folds for row in validation]
        self.assertEqual(len(held_out), 10)
        self.assertEqual(len(set(held_out)), 10)
        for calibration, validation in folds:
            calibration_names = {row["filename"] for row in calibration}
            validation_names = {row["filename"] for row in validation}
            self.assertFalse(calibration_names & validation_names)
            self.assertEqual(len(calibration), 8)
            self.assertEqual(len(validation), 2)

    def test_score_sampling_rejects_anomalous_rows(self) -> None:
        with self.assertRaises(ValueError):
            sample_normal_scores(
                self.normals[:2] + self.anomalies[:1],
                "full_frame",
                max_samples_per_image=100,
                seed=42,
            )

    def test_thresholds_are_calibrated_from_normal_rows_only(self) -> None:
        first = run_normal_only_calibration(
            self.normals + self.anomalies,
            target_fprs=[0.1],
            folds=5,
            seed=42,
            max_samples_per_image=1000,
        )
        changed_anomalies = [
            make_record(row["filename"], "anomaly", offset=100.0)
            for row in self.anomalies
        ]
        second = run_normal_only_calibration(
            self.normals + changed_anomalies,
            target_fprs=[0.1],
            folds=5,
            seed=42,
            max_samples_per_image=1000,
        )
        self.assertEqual(len(first["summary"]), len(PATHS))
        self.assertEqual(len(first["fold_results"]), 5 * len(PATHS))
        for left, right in zip(first["fold_results"], second["fold_results"]):
            self.assertEqual(left["path"], right["path"])
            self.assertEqual(
                left["threshold_from_normal_only"],
                right["threshold_from_normal_only"],
            )
        self.assertIn("calibration normal images only", first["method"])

    def test_normal_calibration_reports_disjoint_normal_fpr(self) -> None:
        report = run_normal_only_calibration(
            self.normals + self.anomalies,
            target_fprs=[0.1],
            folds=5,
            seed=42,
            max_samples_per_image=1000,
        )
        for row in report["fold_results"]:
            self.assertEqual(row["calibration_normal_images"], 8)
            self.assertEqual(row["held_out_normal_images"], 2)
            self.assertEqual(row["anomaly_images"], 2)
            self.assertGreaterEqual(row["held_out_normal_pixel_fpr_within_mask"], 0.0)
            self.assertLessEqual(row["held_out_normal_pixel_fpr_within_mask"], 1.0)

    def test_invalid_target_fpr_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            run_normal_only_calibration(
                self.normals + self.anomalies,
                target_fprs=[0.0],
                folds=5,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
