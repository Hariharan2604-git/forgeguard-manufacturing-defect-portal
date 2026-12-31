# ForgeGuard Vision dataset preparation

## Recommended baseline: binary semantic segmentation

ForgeGuard's recommended VisA experiment now uses **pixel-level semantic segmentation**, not one enclosing bounding box per anomalous image. VisA provides pixel-level anomaly masks, and a semantic model can learn a binary class map:

| Pixel ID | Class | Meaning |
|---:|---|---|
| 0 | background | Normal surface / non-anomalous pixels |
| 1 | defect_region | Pixels marked anomalous by the VisA mask |

Ultralytics YOLO26 semantic models use the `-sem` suffix (for example, `yolo26n-sem.pt`). Their PNG semantic dataset format pairs each image with a single-channel mask of the same filename stem. Pixel values are class IDs; `255` is reserved as an ignore label. See the [Ultralytics semantic segmentation guide](https://docs.ultralytics.com/tasks/semantic) and [semantic dataset format](https://docs.ultralytics.com/datasets/semantic).

The existing detection converter and YOLO box baseline remain in the repository for experiment comparison. The semantic pipeline below is the recommended next experiment because it preserves the original shape and disconnected regions in VisA's masks.

## 1. VisA dataset and licence

The original VisA dataset contains 10,821 images across 12 object subsets, with normal/anomalous image labels and pixel-level anomaly masks. The dataset is licensed under **CC BY 4.0**; retain attribution and cite the dataset when using it. VisA is a research benchmark, not a substitute for images from the actual factory, materials, camera, and lighting where ForgeGuard will be used.

- Dataset description and download: [Amazon Science SPot-the-Difference / VisA](https://github.com/amazon-science/spot-diff)
- Public dataset mirror and licence metadata: [AWS Open Data – VisA](https://registry.opendata.aws/visa/)
- Original data archive: [VisA_20220922.tar](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar)

VisA has 12 object subsets (including four PCB subsets, capsules, candles, macaroni types, cashew, chewing gum, fryum, and pipe fryum). It includes surface flaws and structural anomalies, but it does not cover every industrial component family. Add representative factory images before drawing conclusions about metal, automotive, plastic, or other production components.

## 2. Download and extract VisA

From the repository root:

```bash
git clone --depth 1 https://github.com/amazon-science/spot-diff.git /tmp/spot-diff
mkdir -p api/datasets/VisA
curl -L --fail --retry 3 \
  "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar" \
  -o /tmp/VisA_20220922.tar
tar -xf /tmp/VisA_20220922.tar -C api/datasets/VisA
```

Copy the official high-shot split file:

```bash
mkdir -p api/datasets/VisA/split_csv
cp /tmp/spot-diff/split_csv/2cls_highshot.csv api/datasets/VisA/split_csv/
```

The converter expects the extracted VisA object folders (for example, `candle/`, `capsules/`, and `pcb1/`) under `api/datasets/VisA`.

## 3. Convert VisA to semantic PNG masks

Run the new semantic converter:

```bash
python api/datasets/prepare_visa_semantic.py \
  --visa-root api/datasets/VisA \
  --split-csv api/datasets/VisA/split_csv/2cls_highshot.csv \
  --output api/datasets/forgeguard-semantic-data
```

The converter:

- preserves the official test split;
- creates a stratified validation split from official training rows, grouped by object category and normal/anomaly label;
- copies the source images without recompressing them;
- creates one single-channel PNG mask per image;
- writes mask pixel value `0` for background and `1` for the defect region;
- creates all-zero masks for normal images; and
- writes a `manifest.csv` linking each generated image to its original VisA image, source mask, category, and split.

Expected folder structure:

```text
forgeguard-semantic-data/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── masks/
│   ├── train/
│   ├── val/
│   └── test/
└── manifest.csv
```

The image and mask must have identical filename stems and dimensions. Masks are saved as lossless single-channel PNG files.

## 4. Audit the semantic dataset

Run:

```bash
python api/datasets/audit_visa_semantic.py \
  --dataset api/datasets/forgeguard-semantic-data
```

The audit verifies that every manifest row has an image/mask pair, image and mask dimensions match, masks are grayscale, and only class IDs 0 and 1 are present. It also flags anomalous rows with empty masks and normal rows containing defect pixels.

Do not begin training if the audit reports missing pairs, unexpected class IDs, dimension mismatches, empty anomalous masks, or non-empty normal masks. Investigate the manifest/source files first.

## 5. Visually inspect the masks

Create a contact sheet:

```bash
python api/datasets/preview_visa_semantic.py \
  --dataset api/datasets/forgeguard-semantic-data \
  --split train \
  --output runs/forgeguard-semantic/semantic-mask-review.jpg
```

Open the contact sheet:

```bash
open runs/forgeguard-semantic/semantic-mask-review.jpg
```

The red overlay is the exact binary anomaly mask. Normal examples should have no red overlay. Inspect small defects and disconnected regions at full resolution as well as in the contact sheet.

## 6. Preview model predictions on validation images

After a smoke test, compare the model output against validation ground truth:

```bash
python api/preview_semantic_predictions.py \
  --model runs/semantic/runs/forgeguard-semantic/visa-semantic-smoke/weights/best.pt \
  --dataset api/datasets/forgeguard-semantic-data \
  --split val \
  --imgsz 512 \
  --device mps \
  --output runs/forgeguard-semantic/semantic-prediction-review.jpg
```

The output shows the original image, ground-truth mask overlay, and predicted mask overlay. It prints sampled foreground precision, recall, IoU, Dice, and the number of selected images with no predicted defect pixels. This is a diagnostic sample, not a benchmark result. Use the validation per-class metrics for full-split evaluation.

## 7. Establish the full YOLO validation baseline

The earlier `preview_semantic_predictions.py` samples a small number of images for visual inspection. It is not a full-split benchmark. Evaluate every validation image before comparing architectures:

```bash
python api/evaluate_semantic_validation.py \
  --model runs/semantic/runs/forgeguard-semantic/visa-semantic-weighted-pilot/weights/best.pt \
  --dataset api/datasets/forgeguard-semantic-data \
  --split val \
  --imgsz 512 \
  --batch 2 \
  --device mps \
  --output runs/forgeguard-benchmark/yolo-weighted
```

The script processes all 973 validation images and writes:

- `summary.json` — micro pixel metrics and category-macro metrics;
- `per_category.csv` — defect precision/recall/IoU/Dice, background IoU, pixel accuracy, image AUROC/AP per object subset;
- `per_image.csv` — ground-truth label, predicted defect-area fraction, pixel confusion counts, and per-image IoU;
- `predicted_masks/` — binary predicted PNG masks.

Image AUROC/AP use the predicted defect-area fraction as an image-level ranking score. Pixel metrics use hard class maps; this script does **not** claim pixel AUROC because the semantic prediction interface returns class IDs rather than calibrated pixel probabilities. The official test split is deliberately unavailable in this script.

## 8. Train the YOLO26 semantic model

Install dependencies from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r api/requirements.txt
```

The first run should be a small M1 smoke test, not a long training job:

```bash
python api/train_semantic.py \
  --data api/datasets/forgeguard-semantic.yaml \
  --epochs 2 \
  --imgsz 512 \
  --batch 2 \
  --device mps \
  --workers 0 \
  --name visa-semantic-smoke \
  --cls-pw 0.25
```

If the smoke test completes and validation metrics are produced, review the saved plots and masks. Then run a longer experiment:

```bash
python api/train_semantic.py \
  --data api/datasets/forgeguard-semantic.yaml \
  --epochs 50 \
  --imgsz 512 \
  --batch 2 \
  --device mps \
  --workers 0 \
  --name visa-semantic-baseline \
  --cls-pw 0.25
```

The training script defaults to `yolo26n-sem-ade20k.pt`, a small YOLO26 semantic segmentation checkpoint pretrained on ADE20K. You can override it with `--weights yolo26n-sem.pt`. Ultralytics downloads model weights on first use. The converter output and the dataset YAML use two pixel classes: background and defect region. The `--cls-pw` option applies pixel-frequency class weighting; start with 0.25 for sparse anomaly pixels and compare per-class validation results. A larger value is not automatically better.

## 9. Benchmark normal-only PatchCore

PatchCore is a complementary one-class anomaly detector. It builds a memory bank from **normal training images only**, then returns image anomaly scores and pixel-level anomaly maps by comparing test patches with that normal memory bank. See the [Anomalib PatchCore documentation](https://anomalib.readthedocs.io/en/stable/markdown/guides/reference/models/image/patchcore.html).

ForgeGuard runs PatchCore **one VisA category at a time**. This category-specific setup is not a single universal component model; it provides a fair per-category baseline against the mixed-category YOLO semantic model.

### 9.1 Prepare category-specific folders

The preparation script creates symlinked category folders (with a copy fallback) and does not duplicate the image archive. By default it stages only train and validation; the official test split is not staged:

```bash
python api/datasets/prepare_patchcore_folders.py \
  --dataset api/datasets/forgeguard-semantic-data \
  --output api/datasets/forgeguard-patchcore-data \
  --category candle
```

It places only normal `train` images in each category's PatchCore training folder. The validation folder contains normal images, anomalous images, and their corresponding masks. Anomalous training rows from the two-class VisA split are intentionally excluded from PatchCore fitting. The official test split is not staged or evaluated by default. Only after model selection is frozen should you prepare it explicitly with `--include-test`.

### 9.2 Create an isolated Anomalib environment

Keep PatchCore dependencies separate from the existing YOLO/FastAPI `.venv`:

```bash
python3 -m venv .venv-patchcore
source .venv-patchcore/bin/activate
python -m pip install --upgrade pip
python -m pip install -r api/requirements-patchcore.txt
python -c "import torch, anomalib; print('Anomalib:', anomalib.__version__); print('MPS available:', torch.backends.mps.is_available())"
```

Anomalib 2.9.0 requires Python 3.11 or newer; the repository environment uses Python 3.13.9. PyTorch Lightning supports the Apple MPS accelerator, but its MPS backend is still experimental and some operations may be unsupported. Use `--device mps` if the MPS check is true. If Anomalib/Lightning reports an MPS-specific unsupported operation, rerun with `--device cpu`; do not change the YOLO environment. See the [Lightning MPS guide](https://lightning.ai/docs/pytorch/stable/reference/accelerators/mps_basic.html).

### 9.3 Run one-category pilot first

Start with the candle subset:

```bash
python api/train_patchcore.py \
  --dataset api/datasets/forgeguard-patchcore-data \
  --category candle \
  --device mps \
  --batch-size 4 \
  --workers 0 \
  --coreset-ratio 0.05
```

The script trains the memory bank on normal training images and evaluates only on the candle validation split. Its explicit metrics are image AUROC/F1Max, pixel AUROC/F1, and pixel AUPRO. It writes `validation_metrics.json` and a Lightning checkpoint under `runs/forgeguard-patchcore/candle/`. The official test split is neither staged nor accessed.

If the candle pilot succeeds, repeat for all 12 categories:

```bash
for category in candle capsules cashew chewinggum fryum macaroni1 macaroni2 pcb1 pcb2 pcb3 pcb4 pipe_fryum; do
  python api/train_patchcore.py \
    --dataset api/datasets/forgeguard-patchcore-data \
    --category "$category" \
    --device mps --batch-size 4 --workers 0 --coreset-ratio 0.05 || break
done
```

For a first benchmark, keep the backbone, input preprocessing, coreset ratio, and evaluation split fixed across categories. Record category-level image AUROC, pixel AUROC, image/pixel F1, and AUPRO when the Anomalib evaluator exposes them. Do not compare only image accuracy: localization metrics matter for this project.

The VisA test split must stay untouched while selecting the YOLO or PatchCore approach. After validation-based model selection and threshold design are frozen, run one final held-out test evaluation and record it separately.

## 10. Evaluate the held-out test split

Do not use the test split to choose epochs or tune thresholds. Once a model has been selected using validation results, evaluate the frozen checkpoint once on the held-out test split:

```bash
python api/evaluate_semantic.py \
  --model runs/forgeguard-semantic/visa-semantic-baseline/weights/best.pt \
  --data api/datasets/forgeguard-semantic.yaml \
  --imgsz 512 \
  --batch 2 \
  --device mps
```

Review mean IoU, pixel accuracy, per-class performance where available, false-positive areas, and missed defect pixels. Pixel accuracy alone can be misleading when background pixels dominate. Compare image-level anomaly ranking and pixel-level overlap, and report results separately for each VisA object subset if possible.

After model selection and review, install the checkpoint for the local API:

```bash
cp runs/forgeguard-semantic/visa-semantic-baseline/weights/best.pt models/forgeguard-semantic-best.pt
```

## 11. Run the API and connect the Vision QC page

From the repository root:

```bash
uvicorn app.main:app --app-dir api --host 127.0.0.1 --port 8000 --reload
```

Health endpoint: `http://127.0.0.1:8000/api/v1/health`  
Interactive API docs: `http://127.0.0.1:8000/docs`

The API loads `models/forgeguard-semantic-best.pt` by default and expects a semantic checkpoint. It returns a single-channel PNG mask encoded in the response, connected anomaly regions, anomaly pixel count, and total image coverage. The frontend overlays the pixel mask on the captured image.

For a local webcam test, serve the frontend from a second terminal:

```bash
python3 -m http.server 5500 --directory docs
```

Open `http://localhost:5500/vision-inspection.html`, set the endpoint to `http://127.0.0.1:8000`, and select **Check service**.

## 12. Decision thresholds and safety

PASS/REJECT area thresholds are intentionally **not configured by default**. Without thresholds, the API returns `REVIEW` even when the predicted anomaly mask is empty. This avoids interpreting a model's no-defect output as a guarantee that a part is defect-free.

Only after representative validation should you set both environment variables:

- `FORGEGUARD_PASS_MAX_ANOMALY_FRACTION`
- `FORGEGUARD_REJECT_MIN_ANOMALY_FRACTION`

They are fractions from 0 to 1, not percentages. Choose them using the validation set, review false positives and false negatives, and confirm the policy with a quality inspector. Do not tune on the held-out test split. Model output remains advisory and must not be used as the sole production acceptance or safety control.

## 13. Target factory data

VisA contains consumer objects and electronic assemblies, not all component families in ForgeGuard's UI. Before deployment, collect normal and defective images from the intended metal, machined, automotive, electronic, and plastic components using the actual camera, fixtures, lighting, and production environment. Label pixel masks consistently and keep physical parts or production batches separated between training, validation, and test.

## 14. Previous detection baseline

The earlier box-based experiment is retained for comparison:

- `api/datasets/prepare_visa_yolo.py`
- `api/datasets/forgeguard.yaml`
- `api/train.py`
- `api/datasets/analyze_visa_masks.py`

It collapses each anomaly mask into one enclosing rectangle and therefore cannot preserve separate mask regions or exact defect boundaries. Use it as a historical baseline, not the recommended next model.


### Candle PatchCore pilot result (validation only)

The initial Anomalib 2.9.0 PatchCore pilot completed on candle: 510 normal training images, 90 normal validation images, and 9 anomalous validation images. Results: image AUROC 0.9691, image F1 0.7143, pixel AUROC 0.9991, pixel AUPRO 0.9767, and pixel F1 0.4304. This is a promising but preliminary result: only nine anomalous validation images were available. F1 depends on the selected threshold, and no production conclusion should be drawn from this pilot.

Next, compare against the candle row in YOLO's full-validation `per_category.csv`, inspect PatchCore anomaly-map overlays, and then repeat the validation pilot for the other VisA categories. The official test split remains untouched.


### Candle-only comparison against YOLO (validation only)

Both models were evaluated using the same candle validation subset (90 normal, 9 anomalous images). YOLO's candle row reports precision 0.08296, recall 0.03644, defect IoU 0.02598, defect Dice 0.05064, image AUROC 0.53086, image average precision 0.31313, and zero predicted defect pixels for 62/99 images. PatchCore reports image AUROC 0.96914, image F1 0.71429, pixel AUROC 0.99910, pixel F1 0.43043, and pixel AUPRO 0.97673.

PatchCore is the stronger current candidate on candle. Image AUROC is a useful shared ranking metric, but anomaly scores are produced differently. F1 thresholds/default post-processing are not harmonized, YOLO pixel AUROC/AUPRO and PatchCore defect IoU were not computed, and only 9 anomalous validation images are available. Treat this as preliminary evidence, not a deployment decision. The official test split remains untouched.


### Capsules PatchCore pilot result (validation only)

The Anomalib PatchCore capsules pilot completed successfully. Validation metrics: image AUROC 0.7181069851, image F1 0.5000, pixel AUROC 0.9879207015, pixel F1 0.6591337323, and pixel AUPRO 0.5270077586. Compared with candle, pixel F1 is higher, but image AUROC and AUPRO are lower. This confirms category-dependent behavior. Inspect anomaly heatmaps and sample-level results before model selection; do not infer production readiness from AUROC alone. The held-out test split was not accessed.


### PCB1 PatchCore pilot result (validation only)

The Anomalib PatchCore PCB1 pilot completed successfully. Validation metrics: image AUROC 0.9530864954, image F1 0.7142857313, pixel AUROC 0.9996771216, pixel F1 0.8582490683, and pixel AUPRO 0.9685649872. These are encouraging for the PCB1 subset, but visual anomaly-map review and sample-level error analysis are still required. This is validation-only and does not establish production readiness or generalization to other PCB categories. The held-out test split was not accessed.


### PCB2 PatchCore pilot result (validation only)

The PatchCore PCB2 pilot completed. Validation metrics: image AUROC 0.9444444776, image F1 0.6250, pixel AUROC 0.9909395576, pixel F1 0.0496544018, and pixel AUPRO 0.9678526521. The high ranking metrics alongside very low thresholded pixel F1 warrant inspection of per-image anomaly maps, mask resizing, post-processing, and threshold behavior. Do not assume threshold tuning alone will resolve it. This is validation-only; the held-out test split was not accessed.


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


### PatchCore checkpoint/evaluator consistency fix

The PCB2 diagnostic first failed because Lightning checkpoint restoration found a mismatch between the model's saved custom evaluator and the evaluator reconstructed by the diagnostic script. The repository now centralizes the exact metric configuration in `api/patchcore_metrics.py`. Both `train_patchcore.py` and `diagnose_patchcore_validation.py` call `build_patchcore_evaluator()`, keeping validation/test metric modules and ordering consistent. The diagnostic Engine also keeps checkpointing enabled to match Anomalib's default `ModelCheckpoint` callback.

After pulling the changes, rerun the PCB2 diagnostic using the existing checkpoint. No retraining is required unless checkpoint restoration or prediction fails for a new, separately identified reason.


#### PCB2 diagnostic normal-mask handling

The visualization diagnostic now handles VisA `val/good` images that have no stored PNG mask by using an all-zero ground-truth mask at the original image dimensions. A missing mask for a `val/bad` anomaly image remains a hard error. The category label is derived from the `good`/`bad` validation folder, not inferred from whether the mask happens to contain foreground pixels. This is necessary because normal VisA samples may legitimately omit mask files.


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


The corrected diagnostic additionally writes `focus_case_anomaly_maps.jpg`: a larger 2×2 gallery of the two highest false-positive normal samples and the two anomalous samples with the most missed pixels. It uses the same shared heatmap scale and includes original, ground-truth, raw heatmap, and default prediction panels.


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
