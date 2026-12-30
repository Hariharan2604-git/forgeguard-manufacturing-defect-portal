# ForgeGuard model weights

Place the **validated semantic segmentation checkpoint** here:

`models/forgeguard-semantic-best.pt`

The FastAPI service expects a semantic segmentation model (Ultralytics task `semantic`). The current recommended training pipeline is [`api/train_semantic.py`](../api/train_semantic.py) using the binary VisA semantic dataset.

Model weights are intentionally not committed to Git because checkpoints can be large and may have distribution/licensing restrictions. Train, validate, inspect qualitative overlays, and evaluate on the held-out test split before copying the selected `best.pt` to this filename.

The previous detection-only baseline file `models/forgeguard-best.pt` is not used by the current semantic API.

Until `forgeguard-semantic-best.pt` exists and loads successfully, the health endpoint reports `model_loaded: false` and inspection requests return HTTP 503. No pretrained general-purpose model is presented as a ForgeGuard manufacturing defect model.
