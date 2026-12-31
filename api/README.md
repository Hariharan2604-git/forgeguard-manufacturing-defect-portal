# ForgeGuard Vision API — semantic segmentation

A local FastAPI service that accepts a camera snapshot or uploaded image and runs the trained ForgeGuard **YOLO26 semantic segmentation** model. The current output is a binary pixel map: background (0) or anomaly region (1).

## 1. Create the environment

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r api/requirements.txt
```

## 2. Prepare the VisA semantic dataset

Follow [datasets/README.md](datasets/README.md) to download VisA, prepare the official split, and convert its pixel-level masks:

```bash
python api/datasets/prepare_visa_semantic.py \
  --visa-root api/datasets/VisA \
  --split-csv api/datasets/VisA/split_csv/2cls_highshot.csv \
  --output api/datasets/forgeguard-semantic-data

python api/datasets/audit_visa_semantic.py \
  --dataset api/datasets/forgeguard-semantic-data
```

Preview the exact pixel masks before training:

```bash
python api/datasets/preview_visa_semantic.py \
  --dataset api/datasets/forgeguard-semantic-data \
  --split train \
  --output runs/forgeguard-semantic/semantic-mask-review.jpg
open runs/forgeguard-semantic/semantic-mask-review.jpg
```

## 3. Train a short M1 smoke test

Your Apple M1 environment has already passed an MPS tensor test. Start with a two-epoch smoke test:

```bash
python api/train_semantic.py \
  --data api/datasets/forgeguard-semantic.yaml \
  --epochs 2 --imgsz 512 --batch 2 --device mps --workers 0 \
  --name visa-semantic-smoke
```

If the smoke test completes and the validation plots look reasonable, run a longer experiment:

```bash
python api/train_semantic.py \
  --data api/datasets/forgeguard-semantic.yaml \
  --epochs 50 --imgsz 512 --batch 2 --device mps --workers 0 \
  --name visa-semantic-baseline
```

The default starting weights are `yolo26n-sem-ade20k.pt`. Ultralytics downloads this checkpoint on first use. The model learns two pixel classes: `background` and `defect_region`.

## 4. Evaluate the frozen model on the held-out test set

Use validation results for model selection. Only after the model is frozen should you evaluate the untouched test split:

```bash
python api/evaluate_semantic.py \
  --model runs/forgeguard-semantic/visa-semantic-baseline/weights/best.pt \
  --data api/datasets/forgeguard-semantic.yaml \
  --imgsz 512 --batch 2 --device mps
```

Review mean IoU, pixel accuracy, false-positive regions, missed defects, and per-category results. Pixel accuracy alone can hide poor anomaly recall because normal background pixels dominate many images.

After selecting and reviewing a checkpoint, copy it to the API's expected path:

```bash
cp runs/forgeguard-semantic/visa-semantic-baseline/weights/best.pt \
  models/forgeguard-semantic-best.pt
```

## 5. Establish model quality before camera integration

Run a full validation evaluation for the weighted YOLO checkpoint (all validation images, not the small preview sample):

```bash
python api/evaluate_semantic_validation.py \
  --model runs/semantic/runs/forgeguard-semantic/visa-semantic-weighted-pilot/weights/best.pt \
  --dataset api/datasets/forgeguard-semantic-data \
  --split val --imgsz 512 --batch 2 --device mps \
  --output runs/forgeguard-benchmark/yolo-weighted
```

Review `summary.json`, `per_category.csv`, and `per_image.csv`. The benchmark reports defect precision/recall/IoU/Dice, background IoU, mIoU, pixel accuracy, and image-level AUROC/AP using predicted defect-area fraction. The official test split is not accessed.



### Diagnose PCB2 anomaly maps before starting PCB3

PCB2 reports high ranking metrics but a very low default thresholded pixel F1. Inspect raw maps and the Anomalib post-processor output on validation data before tuning thresholds or moving to the next category:

```bash
python api/diagnose_patchcore_validation.py \
  --dataset api/datasets/forgeguard-patchcore-data \
  --category pcb2 \
  --checkpoint runs/forgeguard-patchcore/pcb2/patchcore.ckpt \
  --device mps \
  --batch-size 4 \
  --workers 0
```

This writes `validation_anomaly_maps.jpg`, `per_image.csv`, and `threshold_diagnostics.json` under `runs/forgeguard-patchcore/pcb2/diagnostics/`. The threshold sweep uses the same validation labels and is diagnostic only; its best F1 is not an unbiased performance estimate and must not be deployed directly. Inspect whether raw maps align with ground-truth masks and whether the default post-processor mask is too conservative or otherwise misaligned. The official test split remains untouched.

### PatchCore PCB2 validation result

PCB2 validation: image AUROC 0.9444444776, image F1 0.6250, pixel AUROC 0.9909395576, pixel F1 0.0496544018, and pixel AUPRO 0.9678526521. The gap between ranking metrics and thresholded pixel F1 warrants anomaly-map inspection and validation-only threshold/post-processing diagnostics before any deployment decision. Held-out test data remains untouched.

### PatchCore PCB1 validation result

PCB1 validation: image AUROC 0.9530864954, image F1 0.7142857313, pixel AUROC 0.9996771216, pixel F1 0.8582490683, and pixel AUPRO 0.9685649872. This is an encouraging category-specific result, but heatmap inspection, sample-level error analysis, and additional category validation remain necessary. The official test split is not used.

### PatchCore capsules validation result

Capsules validation: image AUROC 0.7181069851, image F1 0.5000, pixel AUROC 0.9879207015, pixel F1 0.6591337323, and pixel AUPRO 0.5270077586. Compared with candle, results are category-dependent: capsules has higher pixel F1 but lower image AUROC and AUPRO. Inspect anomaly heatmaps and sample counts before further conclusions. Test data remains untouched.

### Candle-only comparison against YOLO

On the same candle validation subset (90 normal, 9 anomalous images), YOLO reported image AUROC 0.53086, defect recall 0.03644, defect IoU 0.02598, and defect Dice 0.05064. PatchCore reported image AUROC 0.96914, image F1 0.71429, pixel AUROC 0.99910, pixel F1 0.43043, and pixel AUPRO 0.97673. PatchCore is the stronger preliminary candle candidate.

This is not yet a fully harmonized threshold comparison: F1 thresholds differ, YOLO pixel AUROC/AUPRO and PatchCore defect IoU were not computed, and only 9 anomalous validation images were evaluated. Validate all VisA categories and inspect localization overlays before selecting a model. The official test split remains untouched.

### PatchCore normal-only baseline

PatchCore is a separate one-class benchmark trained on normal images only, one VisA category at a time. Its validation results can be compared to YOLO on the same category-specific validation split.

Create an isolated environment so Anomalib cannot change the current YOLO/FastAPI environment:

```bash
python3 -m venv .venv-patchcore
source .venv-patchcore/bin/activate
python -m pip install --upgrade pip
python -m pip install -r api/requirements-patchcore.txt
```

Prepare the candle category folders (symlinks by default; only train/validation are staged, not the official test split):

```bash
python api/datasets/prepare_patchcore_folders.py \
  --dataset api/datasets/forgeguard-semantic-data \
  --output api/datasets/forgeguard-patchcore-data \\
  --category candle
```

Start with one category:

```bash
python api/train_patchcore.py \
  --dataset api/datasets/forgeguard-patchcore-data \
  --category candle --device mps --batch-size 4 --workers 0 \
  --coreset-ratio 0.05
```

If MPS is unsupported by a dependency on your installation, use `--device cpu`. The script fits on normal training images and reports image AUROC/F1Max, pixel AUROC/F1, and pixel AUPRO on validation only. The official test split is not staged or accessed. After the candle pilot works, repeat the same configuration for each of the 12 categories.

Do not install either model into the Vision QC camera API until full validation and a final untouched test evaluation support the choice.

## 6. Start the FastAPI service

From the repository root:

```bash
uvicorn app.main:app --app-dir api --host 127.0.0.1 --port 8000 --reload
```

- Health: http://127.0.0.1:8000/api/v1/health
- API docs: http://127.0.0.1:8000/docs

The health response reports model readiness and whether decision thresholds are configured. The inspection endpoint returns a base64 PNG anomaly mask, connected-region bounding boxes for display, anomaly pixel count, and anomaly area fraction. It does not persist images or inspection records.

## 7. Connect the frontend

In a second terminal:

```bash
python3 -m http.server 5500 --directory docs
```

Open `http://localhost:5500/vision-inspection.html`, set the endpoint to `http://127.0.0.1:8000`, and click **Check service**. Allow camera access if using the webcam.

## 8. Decision policy

The API returns `REVIEW` by default, including when the semantic mask is empty. It does not assume that no predicted anomaly means a defect-free part.

Only after representative validation should both values be explicitly configured:

- `FORGEGUARD_PASS_MAX_ANOMALY_FRACTION`
- `FORGEGUARD_REJECT_MIN_ANOMALY_FRACTION`

Both are fractions between 0 and 1. Choose them with the validation set and quality-team input; never tune them on the held-out test set. Human inspector confirmation remains required.

## Current limitations

- No trained ForgeGuard semantic checkpoint is committed.
- The dataset scripts are committed, but the generated dataset is local and is not in Git.
- VisA is a 12-subset research benchmark, not broad proof of support for every metal, automotive, or plastic component.
- The component profile is metadata; the initial model is one mixed-category binary segmenter, not six separate models.
- API images and inspection records are not persisted.
- Detailed defect-type classification (scratch, crack, dent, corrosion, etc.) is not yet implemented.
- No production acceptance decision should rely solely on this prototype.


### PatchCore checkpoint/evaluator consistency fix

The PCB2 diagnostic first failed because Lightning checkpoint restoration found a mismatch between the model's saved custom evaluator and the evaluator reconstructed by the diagnostic script. The repository now centralizes the exact metric configuration in `api/patchcore_metrics.py`. Both `train_patchcore.py` and `diagnose_patchcore_validation.py` call `build_patchcore_evaluator()`, keeping validation/test metric modules and ordering consistent. The diagnostic Engine also keeps checkpointing enabled to match Anomalib's default `ModelCheckpoint` callback.

After pulling the changes, rerun the PCB2 diagnostic using the existing checkpoint. No retraining is required unless checkpoint restoration or prediction fails for a new, separately identified reason.


#### PCB2 raw-map diagnostic — 30 December 2026

The PatchCore validation diagnostic successfully predicted all 99 PCB2 validation images (90 normal, 9 anomalous). Missing masks for `val/good` samples were correctly treated as all-zero masks; the official test split was not accessed.

Default post-processor micro pixel F1: 0.048595. Default pixel counts: TP 17,967; FP 686,017; FN 17,511.

The first threshold sweep (best tested threshold 0.49113870, F1 0.048563) is superseded and must not be used to rule out threshold/resizing issues. It thresholded the lower-resolution anomaly map first and then enlarged a binary mask using nearest-neighbour interpolation, which can distort small defects. The diagnostic now bilinearly resizes continuous anomaly scores to native image/mask resolution BEFORE thresholding and tests 50 quantiles. Re-run it to obtain corrected metrics. All threshold sweeps use the same validation labels and remain exploratory only; do not deploy a validation-selected threshold.

The earlier PatchCore test metrics reported pixel AUROC 0.99094 and pixel AUPRO 0.96785. High ranking/region-overlap metrics can coexist with poor thresholded F1 when false-positive area is high; this gap requires visual inspection of `validation_anomaly_maps.jpg`, per-image error analysis, and a careful check of mask/heatmap resizing and post-processing. The threshold sweep uses validation labels and is diagnostic only. The held-out test split remains untouched.


#### PCB2 visual review — 30 December 2026

The original contact sheet showed diffuse activations across some PCB boards, including normal samples, and broad/fragmented predicted masks on some anomalous samples. However, that first visualization independently min-max normalized each image's heatmap, so color intensity could not be compared across images and may exaggerate weak local variation. The diagnostic now uses one shared robust score range (validation-wide 1st to 99.5th percentile) for the category contact sheet. Re-inspect the regenerated image before making cross-image intensity or root-cause claims. Spatial observations from the first sheet remain qualitative and are not proof of the underlying cause.

Default mask counts across 99 validation images: TP 17,967, FP 686,017, FN 17,511; derived precision 0.02552, recall 0.50643, F1 0.048595. The nine-point validation-only threshold sweep's best tested point was threshold 0.4911386967, precision 0.02544, recall 0.53323, F1 0.048563. Since this coarse sweep did not materially improve F1, do not treat threshold adjustment alone as a solution.

Next diagnostics before changing the model:
1. Verify ground-truth mask alignment against original images at native resolution for several anomalous samples.
2. Rank the normal validation images by false-positive pixel count and inspect their raw heatmaps.
3. Compare predicted anomaly-area fraction and score distributions between normal and anomalous images.
4. Inspect the anomaly-map interpolation, normalization, and default threshold/post-processing code path.
5. Evaluate a background/PCB-region-of-interest mask or controlled image registration only if native-resolution review confirms the false activations occur outside true defect regions.

Do not tune against the official test split. The current result remains validation-only; keep PCB2 out of camera deployment.


#### PCB2 worst-case per-image analysis — 30 December 2026

The per-image CSV identifies the main failure cases:

Highest false-positive normal samples:
- `pcb2_008532.jpg`: 65,972 false-positive pixels; image score 0.9267.
- `pcb2_008502.jpg`: 24,783 false-positive pixels; image score 0.6415.
- `pcb2_008527.jpg`: 5,210 false-positive pixels; image score 0.5273.
- `pcb2_008557.jpg`: 4,736 false-positive pixels; image score 0.5271.
- `pcb2_008499.jpg`: 179 false-positive pixels; image score 0.5002.

Most missed anomalous samples:
- `pcb2_009082.jpg`: recall 0; 6,515 missed defect pixels.
- `pcb2_009080.jpg`: recall 0; 2,550 missed defect pixels.
- `pcb2_009078.jpg`: recall 0; 2,390 missed defect pixels.
- `pcb2_009076.jpg`: precision 0.0161, recall 0.2317; 2,106 missed pixels.
- `pcb2_009079.jpg`: precision 0.2791, recall 0.6779; 1,861 missed pixels.
- `pcb2_009081.jpg`: precision 0.2587, recall 0.7687; 1,522 missed pixels.

This establishes two distinct error modes: some normal boards receive broad anomaly predictions, while some defective boards receive no predicted pixels. Do not assume a single global threshold can solve both. The screenshot-derived qualitative interpretation remains provisional until these specific originals, masks, raw maps, and predictions are inspected at a useful scale.

The diagnostic script now also writes `error_case_anomaly_maps.jpg`, containing the highest false-positive normal images and the most-missed anomalous images, each with original, ground truth, raw anomaly map, and default mask panels.


#### Corrected native-resolution diagnostic — 30 December 2026

The diagnostic now (1) bilinearly resizes continuous anomaly scores to each original image/mask size before applying candidate thresholds, (2) evaluates 50 validation score quantiles instead of the former 9-point coarse sweep, and (3) uses a shared validation-wide robust heatmap scale so colors are comparable across images in the category. It also records raw map dimensions, native image dimensions and per-map score ranges in `per_image.csv`, and writes these interpolation/normalization settings into `threshold_diagnostics.json`. Previous threshold-sweep F1 results are superseded; rerun PCB2 diagnostics before drawing conclusions about whether thresholding can resolve the low pixel F1.

#### PCB2 corrected native-resolution threshold sweep — 31 December 2026

The corrected diagnostic completed with bilinear upsampling of continuous anomaly scores to native image/mask resolution before thresholding, 50 candidate quantiles, and a shared validation-wide heatmap score scale.

Best of the 50 validation-only candidates:
- Threshold: 0.3588595359
- Pixel F1: 0.0352130600
- Precision: 0.0180142137 (1.80%)
- Recall: 0.7779750832 (77.80%)

Shared heatmap display range: q01 = 0.16174694896; q99.5 = 0.49111872911. The selected threshold is a validation-only diagnostic, not a deployment threshold. The result shows a recall/precision trade-off but does not yield acceptable mask quality: approximately 98.2% of predicted-positive pixels are false positives at this operating point. It does not improve the earlier default post-processor micro F1 of 0.048595. The earlier nine-point low-resolution sweep result is superseded.

Visual review of the shared-scale focused contact sheet suggests that some strong normal-image activations occur near board boundaries or on surrounding grey background, while several anomalous images show weak, diffuse, or spatially displaced activations. This supports testing background/ROI sensitivity, but is not proof of the root cause.

Next investigation: assess PCB foreground ROI versus background anomaly-score distributions on native images, quantify false-positive pixels inside and outside the PCB region, verify mask registration, and then compare a controlled ROI-only diagnostic against the full-frame baseline. Any ROI detector must be derived without using defect masks as input. Do not train or choose a deployment threshold using the official test split.


#### Experimental PCB2 image-only ROI comparison — 31 December 2026

The PatchCore validation diagnostic now supports an opt-in blue-PCB ROI comparison via `--pcb-roi`. It estimates a padded rectangular board region from the original image's Pillow HSV blue-pixel mask, applies morphological closing, and uses only image pixels; ground-truth masks are used only afterward for evaluation. Implausible detections fall back to a full-frame mask and are flagged invalid.

The diagnostic reports full-frame versus ROI-filtered default-mask counts/F1, ROI detection validity, ROI area fraction, ground-truth defect-mask coverage inside the ROI, and paired full-frame/ROI threshold sweeps at the same 50 validation-derived thresholds. It adds an ROI outline and ROI-filtered prediction panel to the high-resolution focus-case gallery. This is an exploratory PCB2-specific color heuristic, not a trained detector and not suitable for other categories without separate validation.

Run with `--pcb-roi` to enable it. A useful ROI must have high defect-mask coverage on anomalous validation images while reducing false-positive pixels on normal images. Reject the approach if it clips real defect masks or if detections are invalid. All scores remain validation-only; do not use the held-out test split for tuning and do not connect this ROI heuristic to the live camera until independently validated.


Run the opt-in PCB2 ROI comparison (validation only):

```bash
python api/diagnose_patchcore_validation.py \
  --dataset api/datasets/forgeguard-patchcore-data \
  --category pcb2 \
  --checkpoint runs/forgeguard-patchcore/pcb2/patchcore.ckpt \
  --device mps \
  --batch-size 4 \
  --workers 0 \
  --pcb-roi
```

The heuristic is intentionally restricted to the PCB2 category. It estimates a padded ROI from blue pixels in the original image and compares full-frame vs ROI-filtered predictions. Review `threshold_diagnostics.json`, `per_image.csv`, and `focus_case_anomaly_maps.jpg`. Accept an ROI only if its detections are valid and it retains nearly all ground-truth defect pixels while materially reducing false positives; any ROI-threshold sweep remains validation-only.


ROI reporting safeguard: the aggregate ground-truth defect coverage is calculated only over anomalous images whose ROI detections passed the detector's plausibility checks. Invalid anomalous-image ROI detections are counted separately and safely fall back to full-frame inference. Mean ROI area is reported only across valid detections. This prevents a failed ROI detector from inflating apparent defect coverage.


#### PCB2 ROI experiment result — 31 December 2026

The opt-in image-only blue-PCB ROI diagnostic completed on all 99 validation images: 99/99 ROI detections passed the plausibility checks and there were 0 invalid anomalous-image detections. The mean rectangular ROI covered 39.1004% of each image. Aggregate ground-truth defect-mask coverage on anomalous validation images was 95.9423%, meaning approximately 4.06% of annotated defect pixels fell outside the detected ROI and would be excluded by filtering.

Default post-processor comparison:
- Full frame: pixel F1 0.0485948; FP 686,017; FN 17,511.
- ROI-filtered: pixel F1 0.0684731; FP 471,345; FN 17,511.
- False-positive reduction: 214,672 pixels (31.29%).
- Normal-image false-positive pixels suppressed: 86,637.
- Derived default ROI precision is approximately 3.67%, with recall approximately 50.64%, assuming the unchanged TP count of 17,967.

The validation-only 50-quantile sweep at the best ROI candidate (threshold 0.3588595359) reported ROI pixel F1 0.0595742, precision 0.0309730, recall 0.7779751. The corresponding full-frame sweep result was F1 0.0352131, precision 0.0180142, recall 0.7779751. This is a relative improvement in the validation sweep, but precision and F1 remain far below acceptable deployment performance. These thresholds were selected on the same validation split and are exploratory only.

Interpretation: rectangular ROI filtering improves pixel F1 and suppresses background false positives, but it does not improve defect sensitivity in the default-mask comparison (FN remains 17,511), and it excludes approximately 4.06% of ground-truth defect pixels at the current 8% padding. Do not deploy this ROI setting or connect it to the live camera yet.

Next step: run a controlled ROI-padding sensitivity experiment (for example 12%, 16%, and 20%) with separate output directories; compare valid detections, mean ROI area, ground-truth coverage, FP, FN, precision, recall and F1. Also inspect anomalous rows in `per_image.csv` sorted by `gt_outside_roi_pixels`. Select no setting merely for F1 if it clips real defect annotations. Any changes must be rechecked on a separate untouched evaluation set after the design is frozen.


#### PCB2 ROI boundary outlier — 31 December 2026

The per-image ROI audit isolates the coverage loss to `pcb2_009078.jpg`. Its validation ground-truth mask contains 2,390 defect pixels. Under the blue-HSV rectangular ROI:
- 8% padding: 1,446 defect pixels outside ROI; 944 retained; 39.48% coverage.
- 12% padding: 1,208 outside; 1,182 retained; 49.46% coverage.
- 16% padding: 960 outside; 1,430 retained; 59.83% coverage.
- 20% padding: 722 outside; 1,668 retained; 69.79% coverage.

The other eight anomalous PCB2 validation images show 100% defect-mask coverage at all four tested paddings. This is a localized ROI-boundary failure, not evidence that all boards need wider crops. The ROI is image-derived from HSV blue pixels; ground-truth masks are only used after detection for coverage measurement.

A new lightweight, no-PatchCore utility `api/inspect_patchcore_roi_case.py` renders the original image with each ROI, overlays ground-truth defect pixels retained inside the ROI in green and excluded pixels in red, and reports raw blue bounds, padded ROI bounds, coverage and area. It does not use the ground-truth mask to construct the ROI.

Run:
```bash
python api/inspect_patchcore_roi_case.py \
  --dataset api/datasets/forgeguard-patchcore-data \
  --category pcb2 \
  --filename pcb2_009078.jpg \
  --paddings 0.08 0.12 0.16 0.20
```

The audit image defaults to `runs/forgeguard-patchcore/pcb2/roi-audit/pcb2_009078_roi_audit.jpg`. Inspect whether the excluded annotation lies beyond the raw blue-board boundary, is caused by a mask/image registration issue, or indicates that the blue-only rectangle is an inadequate representation of this board. Do not adopt a larger global padding or build crop-based PatchCore until this outlier is understood. All results are validation-only.


#### PCB2 asymmetric top-extension boundary diagnostic — 31 December 2026

Inspection of `pcb2_009078.jpg` shows the ground-truth defect mask includes a narrow feature extending above the blue substrate's raw HSV bounding box. A symmetric rectangular padding wastes area on left/right/bottom background while the relevant annotation extends primarily upward. This is a visual hypothesis from the validation audit, not yet a verified root-cause diagnosis of the physical defect or annotation.

The diagnostic utility `api/inspect_patchcore_roi_case.py` now supports `--top-extensions`. It retains a small symmetric side/bottom base margin and varies only the top extension relative to the raw blue-bbox height. This is an audit-only image-derived ROI test; the ground-truth mask is used only to score coverage after each ROI is constructed. It does not run PatchCore and does not alter production inference.

Suggested focused test:
```bash
python api/inspect_patchcore_roi_case.py \
  --dataset api/datasets/forgeguard-patchcore-data \
  --category pcb2 \
  --filename pcb2_009078.jpg \
  --paddings 0.08 \
  --top-extensions 0.40 0.45 0.50 0.55 \
  --output runs/forgeguard-patchcore/pcb2/roi-audit/pcb2_009078_top_extension_audit.jpg
```

Compare defect coverage, excluded annotation pixels and ROI area. If top extension recovers the annotated feature with limited additional area, test the asymmetric rule across the full PCB2 validation set, including normal images, before considering any inference change. Do not tune an automatic ROI using test labels; retain the held-out test split for final evaluation. A broad fixed top margin is not presumed safe for all manufacturing components.


#### PCB2 asymmetric top-padding single-image result — 31 December 2026

The focused annotation-coverage audit of `pcb2_009078.jpg` found that asymmetric top extension can recover the complete ground-truth annotation without enlarging the left, right or bottom margins:
- 40% top extension, 8% sides/bottom: 2,390/2,390 annotated defect pixels retained (100.00% coverage), ROI area 46.85%.
- 45% top extension: 100.00% coverage, ROI area 48.42%.
- 50% top extension: 100.00% coverage, ROI area 49.98%.
- 55% top extension: 100.00% coverage, ROI area 51.62%.

This is a result on one validation outlier only; it does not establish that the asymmetric rule is suitable for all PCB2 images. The primary validation diagnostic `api/diagnose_patchcore_validation.py` now accepts the diagnostic-only `--roi-top-padding` option. With `--roi-padding 0.08 --roi-top-padding 0.40`, it expands only the top side of the image-derived blue-PCB ROI while retaining 8% horizontal and bottom margins. Ground-truth masks are not used in ROI construction.

Next run the entire PCB2 validation split with this setting and compare 99/99 ROI validity, anomalous-image ground-truth coverage, ROI area, normal-image FP suppression, aggregate FP/FN and pixel F1 against the existing uniform-padding baselines. If the rule reduces coverage on any other defect sample or causes unacceptable background FP, revise it rather than adopting it. This remains an experiment on validation data; do not connect it to the camera or select deployment parameters until an independent held-out evaluation has been completed.


#### PCB2 asymmetric ROI validation result — 31 December 2026

The full PCB2 validation diagnostic was run with image-only asymmetric ROI parameters: 8% horizontal/left/right/bottom padding and 40% top padding relative to the raw blue-board bounding-box height.

Observed validation results:
- 99/99 valid ROI detections.
- 9/9 anomalous validation images had valid ROI detections.
- Ground-truth defect-mask coverage across anomalous validation images: 100.00%.
- Mean rectangular ROI area: approximately 49.86% of the source image.
- Full-frame default post-processor: TP 17,967; FP 686,017; FN 17,511; pixel F1 approximately 0.048595.
- Asymmetric ROI-filtered default post-processor: TP 17,967; FP 473,182; FN 17,511; pixel F1 approximately 0.068234.
- False-positive reduction relative to full frame: 212,835 pixels, approximately 31.02%.
- Normal-image false-positive pixels suppressed: 86,637.

Compared with the previous uniform 8% ROI experiment, asymmetric top padding increased annotated defect coverage from approximately 95.92% to 100.00%, while the mean ROI area increased from approximately 39.10% to 49.86%. Pixel F1 changed slightly from approximately 0.068473 to 0.068234, and FP increased from 471,345 to 473,182. The unchanged TP/FN counts indicate that the ROI did not clip ground-truth defect pixels in this validation run; the low recall of the underlying default prediction mask remains unresolved.

**Current decision:** retain 8% horizontal/left/right/bottom padding and 40% top padding as the leading PCB2 validation candidate. This is not a production-approved setting. It is specific to the PCB2 image family and must not be applied to other component categories by assumption.

The threshold sweep is validation-only and is not an unbiased final performance estimate. The held-out test split has not been used. Before live-camera integration, freeze the ROI rule and model configuration, then perform a one-time untouched held-out evaluation. Also evaluate image-level normal/defect decisions and false reject / false accept rates; pixel metrics alone do not establish manufacturing-line performance.

Next work:
1. Audit the 90 normal PCB2 validation images and review residual false-positive regions.
2. Freeze the PCB2 candidate geometry and verify exact image/mask alignment.
3. Build crop-based PatchCore as a separate experiment, training only on consistently preprocessed normal images.
4. Compare full-frame, post-inference ROI filtering and crop-trained inference on the same validation protocol.
5. Preserve all other component categories as separate configurations until their own image-only ROI detectors are validated.


#### PatchCore residual score-separation diagnostic — 31 December 2026

The asymmetric PCB2 validation per-image report shows three anomalous validation images with zero default ROI true-positive pixels:
- `pcb2_009082.jpg`: FN 6,515 / GT 6,515, pixel F1 0.
- `pcb2_009080.jpg`: FN 2,550 / GT 2,550, pixel F1 0.
- `pcb2_009078.jpg`: FN 2,390 / GT 2,390, pixel F1 0.

Other difficult cases include `pcb2_009076.jpg` (FN 2,106 / GT 2,741), `pcb2_009079.jpg` (FN 1,861 / GT 5,778), and `pcb2_009081.jpg` (FN 1,522 / GT 6,581). Across the nine anomalous validation images, aggregate TP/FN remain 17,967/17,511. The ROI coverage fix therefore did not improve model sensitivity.

The ten-row normal-image FP report is concentrated in `pcb2_008532.jpg` (14,069 FP pixels) and `pcb2_008502.jpg` (174 FP pixels); the other eight displayed normal images have zero FP pixels at the default mask. The global FP count also includes non-defect pixels predicted within anomalous images, so normal-image FPs and anomalous-image FPs must be reported separately.

The validation diagnostic now also exports `score_separation_by_image.csv` and per-image continuous anomaly-score statistics:
- mean/median/p90/p95/p99/max score over ground-truth defect pixels;
- p95/p99 score over non-defect pixels inside the ROI;
- fraction of GT pixels scoring above the non-GT ROI p95 and p99.

The JSON summary separately reports normal-image and anomalous-image false-positive pixel totals and lists anomalous images with zero ROI true positives. These score distributions distinguish weak feature separation from a default post-processing threshold that may be too conservative. They are validation diagnostics, not a new trained model or an unbiased test result.

Next step: rerun the asymmetric PCB2 validation diagnostic and inspect `score_separation_by_image.csv` for the three zero-TP cases. If their GT scores remain below the non-GT score tail, investigate PatchCore feature extraction, image alignment, and normal-memory contamination. If GT scores are well separated but default masks remain empty, investigate calibration/post-processing separately. Freeze decisions before evaluating the untouched held-out split.


#### PCB foreground-mask validation experiment — 31 December 2026

A diagnostic-only, image-derived PCB foreground stage is now available for the PCB2 validation workflow. It runs after the established asymmetric rectangular ROI (8% left/right/bottom padding and 40% top padding) and before applying the existing default PatchCore prediction mask.

Implementation:
- `api/pcb_foreground.py` builds a GrabCut foreground mask from the original RGB image, image-derived ROI, and blue HSV foreground seeds.
- Ground-truth masks and anomaly maps are not accepted as inputs to the segmentation function; they are used only afterward by the validation evaluator.
- GrabCut runs on a bounded resolution (default longest dimension 640), then maps its mask back to native resolution.
- The result is constrained to the asymmetric ROI and receives a conservative 7-pixel native-resolution dilation.
- If OpenCV is unavailable, the ROI is invalid, blue seeds are insufficient, GrabCut errors, seed retention is too low, or mask area checks fail, the function fails open to the rectangular ROI. Such images are counted as fallbacks and are not counted as valid foreground segmentations.

The PatchCore validation diagnostic `api/diagnose_patchcore_validation.py` now accepts:
- `--pcb-foreground` (requires `--pcb-roi` and `--category pcb2`)
- `--foreground-max-dimension 640`
- `--foreground-dilation-px 7`
- `--grabcut-iterations 5`

Example full PCB2 validation run:
```bash
python api/diagnose_patchcore_validation.py \
  --dataset api/datasets/forgeguard-patchcore-data \
  --category pcb2 \
  --checkpoint runs/forgeguard-patchcore/pcb2/patchcore.ckpt \
  --device mps \
  --batch-size 4 \
  --workers 0 \
  --pcb-roi \
  --roi-padding 0.08 \
  --roi-top-padding 0.40 \
  --pcb-foreground \
  --foreground-max-dimension 640 \
  --foreground-dilation-px 7 \
  --grabcut-iterations 5 \
  --output runs/forgeguard-patchcore/pcb2/diagnostics-foreground
```

Outputs:
- `threshold_diagnostics.json`: 99-image foreground validity/fallback counts, fallback reasons, mean mask area, valid-anomaly ground-truth coverage, pixel TP/FP/FN/F1, and validation-only threshold sweep.
- `per_image.csv`: ROI and foreground metrics, seed retention, fallback reason, GT coverage, and per-image prediction counts.
- `foreground_masks/*_foreground.png`: native-resolution binary foreground masks.
- `pcb_foreground_audit_contact_sheet.jpg`: difficult normal/anomaly examples with ROI, foreground mask, GT mask and raw anomaly map.
- `focus_case_anomaly_maps.jpg`: expanded side-by-side view including foreground-filtered predictions.

A minimal test file, `api/test_pcb_foreground.py`, checks full-frame fail-open behavior, insufficient-seed fallback, and a synthetic PCB image. Run it with:
```bash
python api/test_pcb_foreground.py
```

Decision gate: this is not a deployed mask and has not yet been run on the user's local 99-image dataset. Accept the foreground approach only if all 99 masks have a measured status, the anomalous validation images retain the required ground-truth coverage, valid-mask coverage is high, false positives decline against the existing asymmetric-ROI baseline, and no meaningful increase in false negatives occurs. Review all fallback reasons and the contact sheet. Keep rectangular ROI as the safe fallback and retain the held-out test split untouched. Live-camera behavior is unchanged.


#### Focused PCB2 foreground boundary / annotation audit — 31 December 2026

A read-only diagnostic is available at `api/inspect_patchcore_foreground_case.py`. It compares the PCB2 validation annotation for `pcb2_009078.jpg` with the saved image-derived foreground masks from the 7/15/21/28-pixel dilation experiments.

The audit reconstructs the same image-only blue-board ROI used by the PatchCore diagnostic (8% sides/bottom and 40% top padding). It separately reports:
- image, ground-truth and saved foreground-mask dimensions, including any nearest-neighbor resize and aspect-ratio warning;
- raw blue-board bbox and padded asymmetric ROI bbox;
- annotation pixels inside/outside the raw blue bbox and asymmetric ROI;
- annotation coverage, excluded pixels, mask IoU, foreground precision against the annotation;
- ground-truth and foreground bounding boxes, bbox IoU/gap, centroids and centroid distance;
- mean/max distance of excluded annotated pixels to the nearest retained foreground pixel (when OpenCV or SciPy distance transforms are available).

The contact sheet includes the original with raw-blue/padded-ROI outlines, ground truth, each foreground mask, and GT-retained/GT-excluded overlays for the 7- and 28-pixel runs. Green pixels are annotation retained by foreground; red pixels are annotation excluded. Blue is the foreground mask, yellow is the ground truth, yellow outline is the raw blue bbox, and green outline is the padded ROI.

Run from the repository root after the four foreground validation experiments:

```bash
python api/inspect_patchcore_foreground_case.py \
  --dataset api/datasets/forgeguard-patchcore-data \
  --category pcb2 \
  --filename pcb2_009078.jpg \
  --foreground-run 7=runs/forgeguard-patchcore/pcb2/diagnostics-foreground \
  --foreground-run 15=runs/forgeguard-patchcore/pcb2/diagnostics-foreground-d15 \
  --foreground-run 21=runs/forgeguard-patchcore/pcb2/diagnostics-foreground-d21 \
  --foreground-run 28=runs/forgeguard-patchcore/pcb2/diagnostics-foreground-d28
```

Outputs default to `runs/forgeguard-patchcore/pcb2/foreground-boundary-audit/pcb2_009078_boundary_audit.jpg`, with matching `.json` and `.csv` metrics. The tool reads only the validation `bad` image, its `ground_truth` annotation, and previously saved foreground masks. It does not load a checkpoint, generate masks, train, mutate source data, or read the held-out test split.

Interpretation:
1. GT outside the raw blue bbox but inside the asymmetric ROI indicates the annotation extends beyond the blue substrate while remaining inside the established padded ROI.
2. GT inside the asymmetric ROI but outside a saved foreground mask indicates GrabCut/foreground refinement is excluding those pixels.
3. GT outside the asymmetric ROI indicates a crop/ROI boundary issue.
4. A dimension/aspect mismatch is an alignment warning; nearest-neighbor resizing allows a diagnostic comparison but does not prove exact registration.

Unit tests are in `api/test_patchcore_foreground_audit.py` and can be run with:
```bash
python api/test_patchcore_foreground_audit.py
```

This is validation-only diagnostic tooling. Do not tune the foreground segmentation from GT masks, modify annotations automatically, change model weights, or enable the mask in the live camera path based on this single case. Review the audit image and metrics first.


#### PCB2 foreground expansion sensitivity sweep — 31 December 2026

The focused boundary audit of `pcb2_009078.jpg` shows that the saved GrabCut foreground masks retain only 26.49%, 31.21%, 35.31%, and 38.83% of the 2,390 annotated defect pixels for the saved 7/15/21/28-pixel configurations respectively. The 28-pixel mask still excludes 1,462 defect pixels. Do not use those foreground masks as hard prediction filters based on this case.

A validation-only 99-image expansion sweep is available at `api/audit_patchcore_foreground_expansion.py`. It starts from the saved 7-pixel foreground masks and applies additional native-resolution elliptical morphology expansions of 0, 7, 14, 21, 28, 42, 56, and 84 pixels (effective nominal expansion approximately 7 through 91 pixels). Every expanded mask is clipped to the independently reconstructed image-only asymmetric ROI (8% sides/bottom and 40% top). Annotations are loaded only after ROI reconstruction and mask expansion, for evaluation.

The sweep enforces exactly 99 validation images by default (90 normal, 9 anomalous). It reports:
- micro ground-truth defect-pixel coverage across all anomalous validation images;
- minimum and mean per-anomaly coverage and the number of anomaly images below 99% coverage;
- normal-image foreground area as a fraction of the ROI, to show how much background exclusion remains;
- foreground area fraction across all 99 images;
- per-image ROI coverage, foreground coverage, excluded defect pixels, mask dimensions and aspect-ratio warnings.

Run from the repository root after the base 7-pixel foreground diagnostic has generated all 99 masks:

```bash
python api/audit_patchcore_foreground_expansion.py \
  --dataset api/datasets/forgeguard-patchcore-data \
  --category pcb2 \
  --foreground-run runs/forgeguard-patchcore/pcb2/diagnostics-foreground \
  --expansions 0 7 14 21 28 42 56 84 \
  --expected-images 99
```

Outputs:
- `runs/forgeguard-patchcore/pcb2/foreground-expansion-audit/foreground_expansion_summary.json`
- `runs/forgeguard-patchcore/pcb2/foreground-expansion-audit/foreground_expansion_summary.csv`
- `runs/forgeguard-patchcore/pcb2/foreground-expansion-audit/foreground_expansion_per_image.csv`
- `runs/forgeguard-patchcore/pcb2/foreground-expansion-audit/foreground_expansion_anomaly_contact_sheet.jpg`

This does not run PatchCore, generate new GrabCut masks, train, change the camera path, or read the held-out test split. Expansion is an exploratory elliptical morphology operation. Do not select an expansion based on aggregate coverage alone: inspect the worst-case anomaly coverage and the normal-image foreground/ROI fractions. If near-complete annotation coverage requires retaining nearly the entire ROI, use the previously validated rectangular ROI as the safer baseline and keep GrabCut masks diagnostic-only.


#### Evaluate foreground expansion against actual PatchCore predictions — 31 December 2026

The 99-image morphology-only sweep showed that +56 px additional elliptical expansion reached 100% micro and minimum defect annotation coverage across the nine PCB2 validation anomalies, while retaining an average 84.02% of the normal-image ROI. This is a geometry result only; it does not establish that the model's anomaly predictions improve.

The PatchCore validation diagnostic now accepts `--foreground-expansions`. It runs the saved checkpoint once on the validation split, creates the base image-only GrabCut masks, expands each mask by the requested additional native-resolution OpenCV elliptical radius, clips it to the image-only PCB ROI, and filters the unchanged Anomalib default binary predictions. This isolates the effect of the spatial mask while keeping the checkpoint and default prediction threshold fixed.

Run from the repository root:

```bash
python api/diagnose_patchcore_validation.py \
  --dataset api/datasets/forgeguard-patchcore-data \
  --category pcb2 \
  --device mps \
  --batch-size 2 \
  --workers 0 \
  --samples-per-class 9 \
  --pcb-roi \
  --roi-padding 0.08 \
  --roi-top-padding 0.40 \
  --pcb-foreground \
  --foreground-dilation-px 7 \
  --foreground-expansions 0 7 14 21 28 42 56 84 \
  --output runs/forgeguard-patchcore/pcb2/diagnostics-foreground-expansion-prediction
```

The prediction audit is written to `runs/forgeguard-patchcore/pcb2/diagnostics-foreground-expansion-prediction/foreground_expansion_prediction_audit/`:
- `summary.json`: TP/FP/FN, pixel F1, precision, recall, normal-image FP, normal FP suppression versus ROI-only predictions, annotation coverage, and normal foreground/ROI fraction for each expansion.
- `per_image.csv`: the same measurements per validation image and expansion radius.

The experiment also writes the ordinary PatchCore diagnostic reports and contact sheets under the output directory. It reads only train/good for the PatchCore memory bank and the 99 validation images (90 normal, 9 anomalous); it does not read the held-out test split or update model weights.

Decision rule: compare every expansion with both the ROI-only prediction baseline and the saved 7-pixel foreground baseline. Do not select +56 px merely because annotation coverage reaches 100%. It is useful only if the fixed model predictions achieve an acceptable F1/recall trade-off while still suppressing meaningful normal-image false positives. The sweep is validation-only and must not be presented as unbiased test performance or connected to the live camera path.



#### PCB2 normal-only threshold calibration — 31 December 2026

The score-separation report for the 99-image validation set showed a maximum pixel anomaly-map score AUC of 0.94691 (this is not Anomalib's image-level `pred_score` AUROC). Median annotated-defect fraction above the same image's non-defect ROI p95 was 0.98587, but the minimum was 0.0. The weakest local separation appeared in `pcb2_009077.jpg`, `pcb2_009080.jpg`, and `pcb2_009078.jpg`. Normal-image false positives were concentrated primarily in `pcb2_008532.jpg` (14,069 ROI false-positive pixels) and `pcb2_008502.jpg` (174).

A normal-only threshold calibration experiment is now available through `api/patchcore_normal_calibration.py`, integrated into `api/diagnose_patchcore_validation.py` using `--normal-calibration-target-fprs`. It splits the 90 normal validation images into deterministic folds. For each fold, it estimates separate thresholds for full-frame, rectangular ROI, and saved GrabCut foreground score pixels using only calibration-fold normal images. The thresholds are evaluated on disjoint held-out normal images and all nine anomalous validation images. Anomaly labels and masks are not used to choose the thresholds. To limit memory, at most 100,000 score pixels are sampled deterministically per calibration normal image.

Run from the repository root:

```bash
python api/diagnose_patchcore_validation.py \
  --dataset api/datasets/forgeguard-patchcore-data \
  --category pcb2 \
  --device mps \
  --batch-size 2 \
  --workers 0 \
  --samples-per-class 9 \
  --pcb-roi \
  --roi-padding 0.08 \
  --roi-top-padding 0.40 \
  --pcb-foreground \
  --foreground-dilation-px 7 \
  --normal-calibration-target-fprs 0.001 0.0025 0.005 0.01 \
  --normal-calibration-folds 5 \
  --normal-calibration-samples-per-image 100000 \
  --output runs/forgeguard-patchcore/pcb2/diagnostics-normal-only-calibration
```

Reports are written to `normal_only_threshold_calibration/summary.json`, `summary.csv`, and `fold_results.csv` within the output directory. For each path and target, inspect the calibrated threshold, held-out normal pixel FPR, normal-image false-alarm rate, anomalous-image pixel precision/recall/F1, minimum per-anomaly recall, and combined pixel metrics.

The five folds evaluate each normal image once as held-out normal data. The same nine anomalous validation images are evaluated under each fold's normal-only threshold, so their fold metrics are repeated measurements under different calibration samples, not five independent anomaly test sets. This remains validation-only evidence. Do not select a production threshold or connect the model to the live camera based on this report; freeze the model and thresholding approach, then evaluate once on an untouched held-out set.



#### PCB2 normal-only calibration: per-anomaly case review — 31 December 2026

The first five-fold normal-only validation calibration printed anomaly-only precision/recall/F1 separately from the held-out normal image false-alarm rate. Anomaly-only precision excludes normal-board false-positive pixels; it must not be described as overall industrial precision. The calibration fold JSON already includes combined precision/recall/F1, which count false positives on held-out normal images as well as non-defect pixels on anomalous images.

To review individual anomalous boards without rerunning PatchCore, use `api/report_patchcore_normal_calibration.py`:

```bash
python api/report_patchcore_normal_calibration.py \
  --input runs/forgeguard-patchcore/pcb2/diagnostics-normal-only-calibration/normal_only_threshold_calibration/summary.json
```

Outputs are written under `normal_only_threshold_calibration/case_review/`:
- `anomaly_case_summary.csv`: one row per path, target FPR, and anomalous image. Includes mean and standard deviation across folds for per-image TP/FP/FN, recall, F1, mask coverage and fold-calibrated threshold, plus recall/F1 ranges.
- `case_review.md`: operating-point summary with both anomaly-only and combined precision/recall/F1, plus the five lowest-recall anomaly cases per path and target FPR.

The same nine anomalous validation images are evaluated in every fold under different normal-only thresholds. Their repeated rows are not independent anomaly test samples. The report script reads saved JSON only; it performs no model inference, threshold selection, or held-out test access.

The diagnostic console summary now prints both anomaly-only P/R/F1 and combined P/R/F1 to avoid treating the former as overall precision. Review per-case failures and combined metrics before proposing any model or threshold change.



#### PCB2 PatchCore per-image failure review and feature-layer ablation — 31 December 2026

The normal-only calibration case review contains 108 rows: nine anomalous PCB2 images × three prediction paths × four target normal-pixel FPRs. Across the evaluated configurations, the best combined validation pixel F1 is 0.0767 for GrabCut foreground at the 0.1% target FPR. At this operating point, held-out normal pixel FPR is 0.12%, normal-image alarm rate is 7.8%, anomaly-only precision/recall/F1 is 0.0411/0.7432/0.0778, and combined precision/recall/F1 is 0.0405/0.7432/0.0767. This is a validation candidate only, not a deployment threshold.

Three failure patterns are visible:
- `pcb2_009078.jpg`: the GrabCut mask retains only about 26.5% of ground-truth defect pixels. At target FPRs up to 0.5%, recall is zero for full-frame, rectangular ROI, and GrabCut paths. At 1%, rectangular ROI recall is about 36.8%, full-frame about 33.6%, and GrabCut about 26.3%. This case needs a separate foreground-mask coverage review, but the zero recall across all paths at lower FPRs indicates that mask geometry is not the only issue.
- `pcb2_009080.jpg`: all paths retain 100% of annotated defect pixels, but recall is zero at target FPRs up to 0.5%; at 1%, recall remains only about 18.5–24.5%. This points to weak local anomaly-score separation rather than a foreground-mask coverage failure.
- `pcb2_009077.jpg`: recall can be high while per-image F1 remains extremely low because of a very large number of false-positive pixels. This case must be reviewed using FP count and F1, not recall alone.

The next controlled model experiment is a **WideResNet50_2 feature-layer ablation**. Keep the dataset split, seed, coreset ratio (0.05), neighbor count (9), image size/preprocessing, and normal-only calibration settings fixed. Compare the existing `layer2 + layer3` baseline with new `layer2`-only and `layer3`-only checkpoints. The working hypothesis is that layer2 may preserve finer local defect detail while layer3 may suppress some low-level texture response; neither is assumed to be better until measured.

`api/train_patchcore.py` now accepts `--layers` and writes `experiment_config.json` beside each checkpoint. Example alternative runs from the repository root:

```bash
python api/train_patchcore.py \
  --dataset api/datasets/forgeguard-patchcore-data \
  --category pcb2 --device mps --batch-size 4 --workers 0 \
  --coreset-ratio 0.05 --num-neighbors 9 --seed 42 \
  --layers layer2 \
  --output runs/forgeguard-patchcore-ablation/layer2-only

python api/train_patchcore.py \
  --dataset api/datasets/forgeguard-patchcore-data \
  --category pcb2 --device mps --batch-size 4 --workers 0 \
  --coreset-ratio 0.05 --num-neighbors 9 --seed 42 \
  --layers layer3 \
  --output runs/forgeguard-patchcore-ablation/layer3-only
```

The existing combined-layer checkpoint is the baseline; preserve it unchanged. After each training run, apply the same validation-only diagnostic and normal-only calibration to its checkpoint, writing to a distinct output directory. Compare combined P/R/F1, held-out normal pixel FPR, normal image alarm rate, per-anomaly minimum recall, and the three known difficult samples. Do not choose a layer set from anomaly-only F1 or recall alone.

The layer ablation changes only which feature maps are used. It is not a retraining cure guarantee. If neither layer set improves combined metrics and difficult-case performance, the next investigation should inspect PatchCore patch-score maps and normal-memory nearest-neighbour matches for `pcb2_009077.jpg`, `pcb2_009078.jpg`, and `pcb2_009080.jpg`, before changing the backbone or training policy. All findings remain validation-only; do not access the official test split until the model, feature layers, and decision policy are frozen.



#### PatchCore ablation checkpoint compatibility

Every new `train_patchcore.py` run writes `experiment_config.json` beside `patchcore.ckpt`. The file records the backbone, selected feature layers, coreset ratio, neighbor count, precision, seed, and split counts.

`diagnose_patchcore_validation.py` reads this file automatically and builds the matching PatchCore model before checkpoint restoration. This is required for layer ablations: a `layer2`-only or `layer3`-only checkpoint must never be loaded into the historic `layer2 + layer3` feature extractor. It also prevents memory-bank configuration drift. For older checkpoints without metadata, diagnostics use the historic defaults (`wide_resnet50_2`, `layer2 + layer3`, coreset ratio 0.05, 9 neighbors).

For new checkpoints, pass the checkpoint path; the diagnostic infers the remaining model settings:

```bash
python api/diagnose_patchcore_validation.py \
  --dataset api/datasets/forgeguard-patchcore-data \
  --category pcb2 \
  --checkpoint runs/forgeguard-patchcore-ablation/layer2-only/pcb2/patchcore.ckpt \
  --device mps --batch-size 2 --workers 0 \
  --samples-per-class 9 \
  --pcb-roi --roi-padding 0.08 --roi-top-padding 0.40 \
  --pcb-foreground --foreground-dilation-px 7 \
  --normal-calibration-target-fprs 0.001 0.0025 0.005 0.01 \
  --normal-calibration-folds 5 \
  --normal-calibration-samples-per-image 100000 \
  --output runs/forgeguard-patchcore-ablation/diagnostics-layer2-only
```

Repeat with the `layer3-only/pcb2/patchcore.ckpt` checkpoint and a distinct output directory. Do not pass a different `--layers`, `--coreset-ratio`, or `--num-neighbors` from the checkpoint metadata; the diagnostic rejects mismatches before inference.

If a checkpoint predates adjacent experiment metadata, the optional `--layers`, `--coreset-ratio`, and `--num-neighbors` flags can specify its known training configuration. Do not guess these values: a guessed architecture can cause missing/unexpected state-dict keys or incompatible nearest-neighbor matrix dimensions.



#### Matched PatchCore feature-layer ablation comparison

Once the three normal-only calibration runs exist (baseline layer2+layer3, layer2-only, layer3-only), build a matched validation comparison without re-running model inference:

```bash
python api/compare_patchcore_ablations.py \
  --baseline runs/forgeguard-patchcore/pcb2/diagnostics-normal-only-calibration/normal_only_threshold_calibration/summary.json \
  --layer2 runs/forgeguard-patchcore-ablation/diagnostics-layer2-only/normal_only_threshold_calibration/summary.json \
  --layer3 runs/forgeguard-patchcore-ablation/diagnostics-layer3-only/normal_only_threshold_calibration/summary.json \
  --output-dir runs/forgeguard-patchcore-ablation/comparison
```

Outputs:
- `ablation_comparison.md`: matched operating-point leaderboard and per-model metrics.
- `ablation_comparison.csv`: one row per model, mask path and target normal FPR, including combined P/R/F1, fold standard deviations, normal pixel FPR, normal-image alarm rate, mask coverage, worst-anomaly recall, worst image filename, and count of zero-mean-recall anomaly images.
- `per_image_comparison.csv`: fold-averaged recall/F1, fold ranges, and ground-truth mask coverage for each anomalous image and operating point.

The comparator rejects reports unless they match on PCB2 validation split, 90 normal / 9 anomalous images, fold count, seed, calibration sampling cap, target-FPR grid, and mask paths. It ranks combined validation F1 only within identical mask-path/target-FPR operating points. Tie-breakers are lower normal-image alarm rate, lower held-out normal pixel FPR, and higher worst-anomaly recall.

This validates declared protocol metadata; it cannot prove the underlying local image bytes, transforms, augmentation settings, coreset selection, or checkpoint selection were identical. Confirm those controls before attributing changes to feature layers. Rankings are exploratory validation evidence, not a production selection or independent test result. The script reads only calibration JSON and does not load models, run inference, select thresholds, or access the official held-out test split.
