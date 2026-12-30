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

## 7. Train the YOLO26 semantic model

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

## 8. Evaluate the held-out test split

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

## 9. Run the API and connect the Vision QC page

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

## 10. Decision thresholds and safety

PASS/REJECT area thresholds are intentionally **not configured by default**. Without thresholds, the API returns `REVIEW` even when the predicted anomaly mask is empty. This avoids interpreting a model's no-defect output as a guarantee that a part is defect-free.

Only after representative validation should you set both environment variables:

- `FORGEGUARD_PASS_MAX_ANOMALY_FRACTION`
- `FORGEGUARD_REJECT_MIN_ANOMALY_FRACTION`

They are fractions from 0 to 1, not percentages. Choose them using the validation set, review false positives and false negatives, and confirm the policy with a quality inspector. Do not tune on the held-out test split. Model output remains advisory and must not be used as the sole production acceptance or safety control.

## 11. Target factory data

VisA contains consumer objects and electronic assemblies, not all component families in ForgeGuard's UI. Before deployment, collect normal and defective images from the intended metal, machined, automotive, electronic, and plastic components using the actual camera, fixtures, lighting, and production environment. Label pixel masks consistently and keep physical parts or production batches separated between training, validation, and test.

## 12. Previous detection baseline

The earlier box-based experiment is retained for comparison:

- `api/datasets/prepare_visa_yolo.py`
- `api/datasets/forgeguard.yaml`
- `api/train.py`
- `api/datasets/analyze_visa_masks.py`

It collapses each anomaly mask into one enclosing rectangle and therefore cannot preserve separate mask regions or exact defect boundaries. Use it as a historical baseline, not the recommended next model.
