"""Unit tests for matched PatchCore feature-layer ablation comparison."""

from __future__ import annotations

import unittest

from compare_patchcore_ablations import build_comparison


def make_report(seed: int = 42, combined_f1: float = 0.05, anomaly_shift: float = 0.0) -> dict:
    summary = {
        "path": "grabcut_foreground",
        "target_normal_pixel_fpr": 0.001,
        "folds": 2,
    }
    metrics = (
        "combined_pixel_precision",
        "combined_pixel_recall",
        "combined_pixel_f1",
        "held_out_normal_pixel_fpr_within_mask",
        "held_out_normal_image_false_alarm_rate",
        "anomaly_pixel_precision",
        "anomaly_pixel_recall_micro",
        "anomaly_pixel_f1_micro",
        "anomaly_pixel_recall_min",
        "anomaly_gt_mask_coverage",
    )
    values = {
        "combined_pixel_precision": 0.04,
        "combined_pixel_recall": 0.7,
        "combined_pixel_f1": combined_f1,
        "held_out_normal_pixel_fpr_within_mask": 0.0012,
        "held_out_normal_image_false_alarm_rate": 0.1,
        "anomaly_pixel_precision": 0.05,
        "anomaly_pixel_recall_micro": 0.7,
        "anomaly_pixel_f1_micro": 0.08,
        "anomaly_pixel_recall_min": 0.2,
        "anomaly_gt_mask_coverage": 0.95,
    }
    for metric in metrics:
        summary[metric + "_mean"] = values[metric]
        summary[metric + "_std"] = 0.01

    folds = []
    for fold in range(2):
        cases = []
        for index in range(9):
            recall = min(1.0, 0.2 + index * 0.08 + anomaly_shift + fold * 0.01)
            cases.append({
                "filename": "pcb2_anomaly_{:02d}.jpg".format(index),
                "pixel_recall": recall,
                "pixel_f1": recall * 0.5,
                "gt_mask_coverage": 0.95,
            })
        folds.append({
            "fold": fold,
            "path": "grabcut_foreground",
            "target_normal_pixel_fpr": 0.001,
            "anomaly_per_image": cases,
        })
    return {
        "category": "pcb2",
        "split": "val",
        "normal_images": 90,
        "anomaly_images": 9,
        "folds": 2,
        "seed": seed,
        "max_calibration_samples_per_image": 100000,
        "target_normal_pixel_fprs": [0.001],
        "paths": ["grabcut_foreground"],
        "summary": [summary],
        "fold_results": folds,
    }


class ComparePatchCoreAblationsTests(unittest.TestCase):
    def test_ranks_only_matched_operating_points_by_combined_f1(self) -> None:
        reports = {
            "baseline": make_report(combined_f1=0.05),
            "layer2_only": make_report(combined_f1=0.08),
            "layer3_only": make_report(combined_f1=0.06),
        }
        rows, image_rows = build_comparison(reports)
        ranks = {row["experiment"]: row["combined_f1_rank"] for row in rows}
        self.assertEqual(ranks, {
            "baseline": 3,
            "layer2_only": 1,
            "layer3_only": 2,
        })
        self.assertEqual(len(rows), 3)
        self.assertEqual(len(image_rows), 27)

    def test_worst_anomaly_case_is_included(self) -> None:
        reports = {
            name: make_report(combined_f1=0.05)
            for name in ("baseline", "layer2_only", "layer3_only")
        }
        rows, _ = build_comparison(reports)
        self.assertTrue(all(row["worst_anomaly_filename"] == "pcb2_anomaly_00.jpg" for row in rows))
        self.assertTrue(all(row["zero_mean_recall_anomaly_images"] == 0 for row in rows))

    def test_mismatched_seed_is_rejected(self) -> None:
        reports = {
            "baseline": make_report(seed=42),
            "layer2_only": make_report(seed=13),
            "layer3_only": make_report(seed=42),
        }
        with self.assertRaisesRegex(ValueError, "seed"):
            build_comparison(reports)

    def test_missing_anomaly_case_is_rejected(self) -> None:
        reports = {
            name: make_report()
            for name in ("baseline", "layer2_only", "layer3_only")
        }
        reports["layer3_only"]["fold_results"][0]["anomaly_per_image"].pop()
        with self.assertRaisesRegex(ValueError, "missing from one or more folds"):
            build_comparison(reports)

    def test_incompatible_target_grid_is_rejected(self) -> None:
        reports = {
            name: make_report()
            for name in ("baseline", "layer2_only", "layer3_only")
        }
        reports["layer2_only"]["target_normal_pixel_fprs"] = [0.005]
        with self.assertRaisesRegex(ValueError, "target FPR grid"):
            build_comparison(reports)


if __name__ == "__main__":
    unittest.main(verbosity=2)
