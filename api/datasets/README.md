# ForgeGuard Vision dataset preparation

ForgeGuard is targeting **multiple manufacturing component profiles** using one defect detector trained on a mixed dataset. The selected component profile is sent as inspection metadata; it does not currently select a separate model.

## 1. Supported defect labels

The starter dataset uses these eight defect classes:

| Class ID | Label |
|---:|---|
| 0 | scratch |
| 1 | crack |
| 2 | dent |
| 3 | corrosion |
| 4 | deformation |
| 5 | missing_component |
| 6 | surface_contamination |
| 7 | misalignment |

Use the same class order in every annotation tool export and in `forgeguard.yaml`.

## 2. Required folder structure

Create the dataset under `api/datasets/forgeguard-data/`:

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

Each image needs a matching YOLO text file with the same base filename. For example, `images/train/part-001.jpg` maps to `labels/train/part-001.txt`.

YOLO detection label rows use:

```text
class_id x_center y_center width height
```

Coordinates are normalized to the image width and height (0 to 1). Class IDs are zero-based. An image with no visible defect should have an empty label file. Keep normal and defective examples in every component profile.

## 3. Multi-category coverage

Include representative samples of all profiles selected in the UI:

- General manufactured components
- Metal components
- Machined parts
- Automotive components
- Electronic assemblies and PCBs
- Plastic moulded components

Capture variations in lighting, orientation, background, camera distance, surface finish, manufacturing batch and defect size. Ensure the validation and test sets contain images from conditions not seen in training.

Avoid leakage: near-identical frames or photos of the same physical part should not be split across train and test.

## 4. Dataset quality and evaluation

Before training:

1. Confirm image rights and dataset licence.
2. Review every bounding box and class ID.
3. Check class imbalance and missing component profiles.
4. Keep a fixed held-out test set.
5. Evaluate per-class precision, recall, mAP, confusion cases and false negatives.
6. Test on new images and real camera conditions before setting operational thresholds.

Do not use the model to accept or reject production parts until its performance and operating limits have been independently reviewed. The confidence thresholds in the API are starting configuration values, not validated quality limits.
