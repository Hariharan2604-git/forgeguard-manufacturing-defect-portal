# ForgeGuard Vision dataset preparation

## Initial multi-category baseline: VisA

For the first multi-category defect/no-defect baseline, use the **Visual Anomaly (VisA)** dataset. The original dataset contains 10,821 images across 12 object subsets, with normal/anomalous image labels and pixel-level anomaly masks. The dataset is licensed under **CC BY 4.0**; retain attribution and the dataset citation when using it. It is a research benchmark, not a substitute for images from the actual factory, materials, camera, and lighting where ForgeGuard will be used.

- Dataset description and download: [Amazon Science SPot-the-Difference / VisA](https://github.com/amazon-science/spot-diff)
- Public dataset mirror and licence metadata: [AWS Open Data – VisA](https://registry.opendata.aws/visa/)
- Original data archive: [VisA_20220922.tar](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar)

VisA has 12 object subsets (including four PCB subsets, capsules, candles, macaroni types, cashew, chewing gum, fryum, and pipe fryum). It includes surface flaws such as scratches, dents, colour spots and cracks, as well as structural anomalies such as misplacement and missing parts. It does not cover every industrial component family, so add representative factory images before drawing conclusions about metal, automotive or plastic production.

## 1. Download and prepare VisA

From the repository root, clone the official dataset utilities and download the VisA archive:

```bash
git clone https://github.com/amazon-science/spot-diff.git /tmp/spot-diff
mkdir -p api/datasets/VisA
curl -L "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar" -o /tmp/VisA_20220922.tar
tar -xf /tmp/VisA_20220922.tar -C api/datasets/VisA
```

Copy the official high-shot split file into the dataset folder:

```bash
mkdir -p api/datasets/VisA/split_csv
cp /tmp/spot-diff/split_csv/2cls_highshot.csv api/datasets/VisA/split_csv/
```

Then convert the image/mask annotations to the one-class YOLO format used by ForgeGuard:

```bash
python api/datasets/prepare_visa_yolo.py \
  --visa-root api/datasets/VisA \
  --split-csv api/datasets/VisA/split_csv/2cls_highshot.csv \
  --output api/datasets/forgeguard-data
```

The converter preserves the official test split. It creates a validation split from the official training rows by category and normal/anomaly label. It converts each anomalous pixel mask to one enclosing bounding box. Review the generated images and labels before training; a single enclosing box is a simple localization baseline and can merge multiple separate defect regions.

## 2. Initial model label

The first model has one detection class:

| Class ID | Label | Meaning |
|---:|---|---|
| 0 | defect_region | A visible anomalous region, not a specific defect taxonomy |

The component profile (general, metal, machined, automotive, electronic/PCB, or plastic) is sent to the API as metadata. It does not select a separate model. The initial detector is trained on a mixed set of component/object categories. More detailed classes such as scratch, crack and dent can be added after the one-class baseline is working and an appropriate set of labelled bounding boxes is available.

## 3. Expected YOLO folder structure

The conversion script creates:

```text
forgeguard-data/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Each image has a matching YOLO text file with the same base filename. Each row is:

```text
class_id x_center y_center width height
```

Coordinates are normalized to image width/height (0 to 1). Class IDs are zero-based. Normal images get empty label files.

## 4. Add target factory images

Before using ForgeGuard for actual component inspection, collect normal and defective images from the intended component families using the intended camera, mounting distance, lighting and production environment. Add examples for each selected UI profile:

- General manufactured components
- Metal components
- Machined parts
- Automotive components
- Electronic assemblies and PCBs
- Plastic moulded components

Keep part-level or production-batch-level groups separate between train, validation and test to reduce leakage. Add defect masks/bounding boxes with consistent labelling. The validation and test sets should include unseen physical parts and camera conditions.

## 5. Visual annotation review

Before relying on a few sampled images, quantify all source anomaly masks using the coverage audit:

```bash
python api/datasets/analyze_visa_masks.py \
  --visa-root api/datasets/VisA \
  --split-csv api/datasets/VisA/split_csv/2cls_highshot.csv \
  --source-split all \
  --report runs/forgeguard/mask-audit.csv
```

The report measures mask pixels divided by the area of the single enclosing box, the fraction of the full image covered by the box, and the number of disconnected mask regions. A low mask-fill ratio or multiple separated regions indicates that one box may contain too much normal background; consider a segmentation model or multiple boxes rather than assuming a single box is adequate. Review the per-category and overall statistics, plus flagged examples. The thresholds are review flags, not automatic pass/fail criteria.

First compare the original image, original pixel-level mask, and the enclosing box derived by ForgeGuard:

```bash
python api/datasets/preview_visa_masks.py \
  --visa-root api/datasets/VisA \
  --split-csv api/datasets/VisA/split_csv/2cls_highshot.csv \
  --source-split train \
  --output runs/forgeguard/visa-mask-review.jpg
```

Open `runs/forgeguard/visa-mask-review.jpg`. The yellow overlay is the original VisA pixel-level anomaly mask. The red inner rectangle is the single enclosing box used by the YOLO converter. Normal examples should have no mask. Confirm that the red box encloses the yellow pixels and note when it also includes excessive normal background. One enclosing box can be a poor representation when a mask contains multiple disconnected defect regions.

Then review the converted image/label pairs:

```bash
python api/datasets/preview_yolo_labels.py \
  --dataset api/datasets/forgeguard-data \
  --split train \
  --output runs/forgeguard/annotation-review.jpg
```

The contact-sheet tile borders are neutral grey layout frames, not defect annotations. Yellow pixels show the source anomaly mask; only the smaller inner red rectangle is the YOLO enclosing box.

The converter clamps normalized box centers to keep pixel-derived boxes inside image boundaries and writes ten decimal places to avoid tiny out-of-range edges caused by rounding.

## 6. Evaluation

Before setting operational thresholds:

1. Confirm the dataset licence and attribution requirements.
2. Review converted bounding boxes visually.
3. Check image, mask and label counts per category and split.
4. Evaluate precision, recall, mAP, confusion cases and false negatives on a held-out test set.
5. Report results per component profile as well as overall.
6. Test on images from a different source or real camera conditions.
7. Calibrate the detection/reject thresholds using validation data, not the test set.

The API's current thresholds are starter defaults only. A no-detection output is not proof that a component is defect-free. A quality inspector must confirm production disposition.
