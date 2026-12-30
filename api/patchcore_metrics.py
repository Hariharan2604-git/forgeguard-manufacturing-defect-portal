"""Shared PatchCore evaluator factory.

Keep the metric modules and their ordering identical for training, testing,
checkpoint restoration, and prediction diagnostics. Lightning checkpoints
persist metric states, so changing the evaluator changes checkpoint keys.
"""

from anomalib.metrics import AUPRO, AUROC, Evaluator, F1Max, F1Score


def build_patchcore_evaluator() -> Evaluator:
    """Return the canonical ForgeGuard PatchCore evaluator."""
    return Evaluator(
        val_metrics=[
            AUROC(fields=["pred_score", "gt_label"], prefix="image_"),
            F1Max(fields=["pred_score", "gt_label"], prefix="image_"),
        ],
        test_metrics=[
            AUROC(fields=["pred_score", "gt_label"], prefix="image_"),
            AUROC(fields=["anomaly_map", "gt_mask"], prefix="pixel_"),
            F1Score(fields=["pred_label", "gt_label"], prefix="image_"),
            F1Score(fields=["pred_mask", "gt_mask"], prefix="pixel_"),
            AUPRO(fields=["anomaly_map", "gt_mask"], prefix="pixel_"),
        ],
        compute_on_cpu=True,
    )
