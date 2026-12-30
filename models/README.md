# ForgeGuard model weights

Place the **validated** Ultralytics detection checkpoint here:

`models/forgeguard-best.pt`

Model weights are intentionally not committed to Git because checkpoint files can be large and may have distribution/licensing restrictions. Train the model using `api/train.py`, evaluate it on the held-out test set, then copy the approved best checkpoint into this folder.

Until this file exists and loads successfully, the API health endpoint reports `model_loaded: false` and inspection requests return HTTP 503. No placeholder or pretrained general-object model is presented as a manufacturing defect detector.
