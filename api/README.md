# ForgeGuard Vision API

A local FastAPI service that accepts a camera snapshot or uploaded image and runs the trained ForgeGuard YOLO defect detector.

## 1. Create an environment

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r api/requirements.txt
```

On Windows, activate with `.venv\\Scripts\\activate`.

## 2. Prepare data and train

Create the folders and labelled images described in [datasets/README.md](datasets/README.md), then run:

```bash
python api/train.py --data api/datasets/forgeguard.yaml --epochs 100 --imgsz 640 --batch 8
```

The starter dataset workflow uses the VisA multi-object anomaly benchmark, converts its pixel-level masks into one `defect_region` bounding box per anomalous image, and keeps normal images as empty-label samples. VisA covers 12 object subsets; it is a useful research baseline, not a replacement for factory images from your actual component profiles. It is licensed under CC BY 4.0; retain attribution. See [datasets/README.md](datasets/README.md) for download and conversion instructions. Training downloads the pretrained `yolo26n.pt` starting checkpoint when required by Ultralytics. Use saved metrics and held-out test images to select a model and thresholds.

After evaluation, copy the chosen best checkpoint to:

```text
models/forgeguard-best.pt
```

## 3. Start the inference API

Run this command from the repository root:

```bash
uvicorn app.main:app --app-dir api --host 127.0.0.1 --port 8000 --reload
```

Then open:

- Health: http://127.0.0.1:8000/api/v1/health
- Interactive API docs: http://127.0.0.1:8000/docs

The health route stays available if weights are missing. It reports `model_loaded: false`; the inspect route returns HTTP 503 until a model is installed.

## 4. Connect the website

For a local webcam test, open a second terminal in the repository root and run `python3 -m http.server 5500 --directory docs`, then open `http://localhost:5500/vision-inspection.html`. You can also open the GitHub Pages Vision Inspection page over HTTPS. Set the inference endpoint field to `http://127.0.0.1:8000` and select **Check service**.

The browser must grant webcam permission. `getUserMedia()` requires a secure context such as HTTPS or localhost. The API also needs the frontend origin in `FORGEGUARD_CORS_ORIGINS`.

## 5. API contract

`GET /api/v1/health` reports API and model readiness.

`POST /api/v1/inspect` accepts multipart form data:

- `file`: PNG, JPEG, or WebP image (up to 8 MB by default)
- `component_category`: one of the UI component profiles
- `station`: station identifier

The first detector uses one class, `defect_region`, so its output indicates anomaly presence and approximate location rather than naming a specific defect type. The response contains `verdict`, `detections`, pixel-coordinate bounding boxes, image dimensions, model version and inspection ID.

## Important current limitations

- No trained ForgeGuard checkpoint is included.
- The dataset folders are templates and contain no training images.
- The API does not persist images or inspection history.
- The UI history and counters live only in the current browser session.
- The component profile is recorded as metadata; the initial detector is one mixed-category model rather than six profile-specific models.
- The initial detector uses one class (`defect_region`), not a detailed scratch/crack/dent taxonomy. More defect classes require additional labelled examples.
- PASS / REVIEW / REJECT thresholds require validation on representative data. A no-detection output is not proof that a part is defect-free.
- A human quality inspector must confirm production disposition.
