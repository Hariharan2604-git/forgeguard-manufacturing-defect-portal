"""ForgeGuard Vision Inspection API.

This service accepts a single inspection image and runs a locally installed,
trained Ultralytics YOLO defect detector. It deliberately refuses to inspect
when model weights are missing; it never fabricates model results.
"""

from __future__ import annotations

import io
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "forgeguard-best.pt"
MODEL_PATH = Path(os.getenv("FORGEGUARD_MODEL_PATH", str(DEFAULT_MODEL_PATH))).expanduser()
MAX_IMAGE_BYTES = int(os.getenv("FORGEGUARD_MAX_IMAGE_BYTES", str(8 * 1024 * 1024)))
MAX_IMAGE_PIXELS = int(os.getenv("FORGEGUARD_MAX_IMAGE_PIXELS", "25000000"))
IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
COMPONENT_PROFILES = {
    "general_component",
    "metal_component",
    "machined_part",
    "automotive_part",
    "electronic_component",
    "plastic_component",
}
INFERENCE_SIZE = int(os.getenv("FORGEGUARD_IMAGE_SIZE", "640"))
MIN_DETECTION_SCORE = float(os.getenv("FORGEGUARD_MIN_SCORE", "0.25"))
REJECT_SCORE = float(os.getenv("FORGEGUARD_REJECT_SCORE", "0.60"))
MODEL_VERSION = os.getenv("FORGEGUARD_MODEL_VERSION", "forgeguard-custom-detector")

app = FastAPI(
    title="ForgeGuard Vision API",
    version="0.1.0",
    description="Local image-inference service for the ForgeGuard manufacturing inspection prototype.",
)

default_origins = [
    "https://hariharan2604-git.github.io",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
    "http://localhost:5501",
    "http://127.0.0.1:5501",
]
allowed_origins = [
    item.strip()
    for item in os.getenv("FORGEGUARD_CORS_ORIGINS", ",".join(default_origins)).split(",")
    if item.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)

model: Any | None = None
model_load_error: str | None = None


def load_model() -> None:
    """Load a custom checkpoint when available; keep API health readable without it."""
    global model, model_load_error

    if not MODEL_PATH.is_file():
        model = None
        model_load_error = f"Model weights not found at {MODEL_PATH}"
        return

    try:
        from ultralytics import YOLO

        model = YOLO(str(MODEL_PATH))
        model_load_error = None
    except Exception as exc:  # keep health endpoint available for diagnosis
        model = None
        model_load_error = f"Could not load model: {type(exc).__name__}: {exc}"


@app.on_event("startup")
def on_startup() -> None:
    load_model()


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "ForgeGuard Vision API", "docs": "/docs", "health": "/api/v1/health"}


@app.get("/api/v1/health")
def health() -> dict[str, Any]:
    return {
        "service": "forgeguard-vision-api",
        "status": "ready" if model is not None else "model_unavailable",
        "model_loaded": model is not None,
        "model_name": MODEL_PATH.name if model is not None else None,
        "model_version": MODEL_VERSION if model is not None else None,
        "message": "Model is loaded." if model is not None else model_load_error,
        "supported_component_profiles": sorted(COMPONENT_PROFILES),
        "max_image_bytes": MAX_IMAGE_BYTES,
    }


def decode_image(contents: bytes) -> tuple[np.ndarray, int, int]:
    """Validate and decode image bytes into an RGB NumPy array."""
    try:
        with Image.open(io.BytesIO(contents)) as image:
            image.verify()
        with Image.open(io.BytesIO(contents)) as image:
            width, height = image.size
            if width < 64 or height < 64:
                raise HTTPException(status_code=422, detail="Image must be at least 64 × 64 pixels.")
            if width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="Image dimensions exceed the configured pixel limit.")
            rgb = np.asarray(image.convert("RGB"))
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=415, detail="Uploaded content is not a valid supported image.") from exc

    return rgb, width, height


def run_model(rgb_image: np.ndarray) -> list[dict[str, Any]]:
    """Run the configured detector and normalize the result schema."""
    if model is None:
        raise RuntimeError("The ForgeGuard model is not loaded.")

    # Ultralytics accepts NumPy images in OpenCV BGR channel order.
    bgr_image = rgb_image[:, :, ::-1].copy()
    prediction = model.predict(
        source=bgr_image,
        conf=MIN_DETECTION_SCORE,
        imgsz=INFERENCE_SIZE,
        verbose=False,
    )[0]

    names = prediction.names
    boxes = prediction.boxes
    detections: list[dict[str, Any]] = []

    if boxes is None:
        return detections

    for box in boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())
        coordinates = [float(value) for value in box.xyxy[0].tolist()]
        if isinstance(names, dict):
            label = str(names.get(class_id, class_id))
        else:
            label = str(names[class_id])

        detections.append(
            {
                "class_id": class_id,
                "label": label,
                "confidence": round(confidence, 5),
                "box": {
                    "x1": round(coordinates[0], 2),
                    "y1": round(coordinates[1], 2),
                    "x2": round(coordinates[2], 2),
                    "y2": round(coordinates[3], 2),
                },
            }
        )

    return detections


def decide_verdict(detections: list[dict[str, Any]]) -> tuple[str, str]:
    """Starter policy only: thresholds must be tuned using validation data."""
    if not detections:
        return (
            "PASS",
            "The loaded detector returned no defect detections. This is not a guarantee that the component is defect-free.",
        )

    highest_score = max(item["confidence"] for item in detections)
    if highest_score >= REJECT_SCORE:
        return (
            "REJECT",
            "At least one defect detection exceeded the configured reject score. A quality inspector must confirm disposition.",
        )

    return (
        "REVIEW",
        "The detector returned a low-to-medium score defect candidate. Human inspection is required.",
    )


@app.post("/api/v1/inspect")
async def inspect_image(
    file: UploadFile = File(..., description="One PNG, JPEG, or WebP inspection image."),
    component_category: str = Form(...),
    station: str = Form("station-01"),
) -> dict[str, Any]:
    """Inspect one captured frame. No image is permanently stored by this endpoint."""
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="AI model is not installed. Add a validated checkpoint at models/forgeguard-best.pt and restart the API.",
        )

    if component_category not in COMPONENT_PROFILES:
        raise HTTPException(status_code=422, detail="Unsupported component profile.")

    if file.content_type not in IMAGE_TYPES:
        raise HTTPException(status_code=415, detail="Only PNG, JPEG, and WebP images are accepted.")

    contents = await file.read(MAX_IMAGE_BYTES + 1)
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(contents) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the configured upload size limit.")

    rgb_image, width, height = decode_image(contents)

    try:
        detections = await run_in_threadpool(run_model, rgb_image)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Model inference failed: {type(exc).__name__}: {exc}") from exc
    finally:
        await file.close()

    verdict, decision_note = decide_verdict(detections)

    return {
        "inspection_id": str(uuid.uuid4()),
        "inspected_at": datetime.now(timezone.utc).isoformat(),
        "component_category": component_category,
        "station": station[:80],
        "verdict": verdict,
        "decision_note": decision_note,
        "detections": detections,
        "detection_count": len(detections),
        "image_width": width,
        "image_height": height,
        "model_version": MODEL_VERSION,
        "model_file": MODEL_PATH.name,
        "thresholds": {
            "minimum_detection_score": MIN_DETECTION_SCORE,
            "reject_score": REJECT_SCORE,
        },
        "persistence": "not_configured",
    }
