"""ForgeGuard Vision Inspection API — semantic anomaly segmentation.

The service accepts an image and runs a trained Ultralytics YOLO26 semantic
segmentation model. It returns a pixel-level anomaly mask and connected
components. PASS/REJECT decisions remain REVIEW-only until explicit,
validation-calibrated area thresholds are configured.
"""

from __future__ import annotations

import base64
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
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "forgeguard-semantic-best.pt"
MODEL_PATH = Path(os.getenv("FORGEGUARD_MODEL_PATH", str(DEFAULT_MODEL_PATH))).expanduser()
MODEL_TASK = os.getenv("FORGEGUARD_MODEL_TASK", "semantic").strip().lower()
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
MIN_REGION_PIXELS = int(os.getenv("FORGEGUARD_MIN_REGION_PIXELS", "8"))
MODEL_VERSION = os.getenv("FORGEGUARD_MODEL_VERSION", "forgeguard-semantic-baseline")

PASS_MAX_AREA = os.getenv("FORGEGUARD_PASS_MAX_ANOMALY_FRACTION")
REJECT_MIN_AREA = os.getenv("FORGEGUARD_REJECT_MIN_ANOMALY_FRACTION")


def parse_fraction(value: str | None) -> float | None:
    if value is None or value.strip() == "":
        return None
    try:
        result = float(value)
    except ValueError:
        return None
    return result if 0.0 <= result <= 1.0 else None


PASS_MAX_FRACTION = parse_fraction(PASS_MAX_AREA)
REJECT_MIN_FRACTION = parse_fraction(REJECT_MIN_AREA)
THRESHOLDS_CONFIGURED = (
    PASS_MAX_FRACTION is not None
    and REJECT_MIN_FRACTION is not None
    and PASS_MAX_FRACTION < REJECT_MIN_FRACTION
)

app = FastAPI(
    title="ForgeGuard Vision API",
    version="0.2.0",
    description="Semantic segmentation service for pixel-level manufacturing anomaly inspection.",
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
    """Load semantic checkpoint when available; keep health endpoint readable without it."""
    global model, model_load_error

    if MODEL_TASK != "semantic":
        model = None
        model_load_error = "FORGEGUARD_MODEL_TASK must be 'semantic' for this API version."
        return

    if not MODEL_PATH.is_file():
        model = None
        model_load_error = "Semantic model weights not found at {}".format(MODEL_PATH)
        return

    try:
        from ultralytics import YOLO

        model = YOLO(str(MODEL_PATH), task="semantic")
        if getattr(model, "task", "semantic") != "semantic":
            raise ValueError("The configured checkpoint is not a semantic segmentation model.")
        model_load_error = None
    except Exception as exc:
        model = None
        model_load_error = "Could not load semantic model: {}: {}".format(type(exc).__name__, exc)


@app.on_event("startup")
def on_startup() -> None:
    load_model()


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "ForgeGuard Vision API",
        "task": "semantic_segmentation",
        "docs": "/docs",
        "health": "/api/v1/health",
    }


@app.get("/api/v1/health")
def health() -> dict[str, Any]:
    thresholds_ready = THRESHOLDS_CONFIGURED
    return {
        "service": "forgeguard-vision-api",
        "status": "ready" if model is not None else "model_unavailable",
        "model_loaded": model is not None,
        "model_task": MODEL_TASK,
        "model_name": MODEL_PATH.name if model is not None else None,
        "model_version": MODEL_VERSION if model is not None else None,
        "message": "Semantic model is loaded." if model is not None else model_load_error,
        "decision_thresholds_configured": thresholds_ready,
        "decision_note": (
            "Area thresholds are configured; human review is still required."
            if thresholds_ready
            else "No calibrated area thresholds are configured; inspection verdicts will remain REVIEW."
        ),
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
        raise HTTPException(
            status_code=415,
            detail="Uploaded content is not a valid supported image.",
        ) from exc

    return rgb, width, height


def decide_verdict(anomaly_fraction: float) -> tuple[str, str]:
    """Use only explicit thresholds that must be calibrated on validation data."""
    if not THRESHOLDS_CONFIGURED:
        return (
            "REVIEW",
            "Pixel segmentation completed, but calibrated PASS/REJECT area thresholds are not configured. "
            "A quality inspector must review the mask.",
        )

    if anomaly_fraction <= float(PASS_MAX_FRACTION):
        return (
            "PASS",
            "Predicted anomaly area is at or below the configured review threshold. "
            "This is not proof that the component is defect-free; inspector confirmation remains required.",
        )
    if anomaly_fraction >= float(REJECT_MIN_FRACTION):
        return (
            "REJECT",
            "Predicted anomaly area exceeds the configured reject threshold. "
            "A quality inspector must confirm the disposition.",
        )
    return (
        "REVIEW",
        "Predicted anomaly area is between the configured thresholds. Human verification is required.",
    )


def run_model(rgb_image: np.ndarray) -> dict[str, Any]:
    """Run semantic inference and return the binary mask plus connected regions."""
    if model is None:
        raise RuntimeError("The ForgeGuard semantic model is not loaded.")

    import cv2

    # Ultralytics accepts NumPy images in OpenCV BGR channel order.
    bgr_image = rgb_image[:, :, ::-1].copy()
    prediction = model.predict(
        source=bgr_image,
        imgsz=INFERENCE_SIZE,
        verbose=False,
    )[0]

    semantic_result = getattr(prediction, "semantic_mask", None)
    if semantic_result is None:
        raise RuntimeError("The loaded checkpoint did not return a semantic_mask result.")

    class_map = semantic_result.data
    if hasattr(class_map, "detach"):
        class_map = class_map.detach().cpu().numpy()
    class_map = np.asarray(class_map).squeeze()

    if class_map.ndim != 2:
        raise RuntimeError("Expected a 2D semantic class map, received shape {}.".format(class_map.shape))

    defect_class_id = 1
    names = getattr(prediction, "names", {})
    if isinstance(names, dict):
        for class_id, name in names.items():
            if str(name).strip().casefold() == "defect_region":
                defect_class_id = int(class_id)
                break

    height, width = rgb_image.shape[:2]
    if class_map.shape != (height, width):
        mask_image = Image.fromarray(class_map.astype(np.uint8), mode="L")
        mask_image = mask_image.resize((width, height), Image.Resampling.NEAREST)
        class_map = np.asarray(mask_image)

    binary_mask = (class_map == defect_class_id).astype(np.uint8)
    anomaly_pixels = int(binary_mask.sum())
    total_pixels = int(binary_mask.size)
    anomaly_fraction = anomaly_pixels / total_pixels if total_pixels else 0.0

    component_count, component_labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_mask,
        connectivity=8,
    )
    regions: list[dict[str, Any]] = []
    for component_id in range(1, component_count):
        x, y, box_width, box_height, area = [int(value) for value in stats[component_id]]
        if area < MIN_REGION_PIXELS:
            continue
        regions.append({
            "region_id": len(regions) + 1,
            "label": "defect_region",
            "box": {
                "x1": x,
                "y1": y,
                "x2": x + box_width,
                "y2": y + box_height,
            },
            "pixel_count": area,
            "image_fraction": area / total_pixels,
        })

    mask_buffer = io.BytesIO()
    Image.fromarray((binary_mask * 255).astype(np.uint8), mode="L").save(mask_buffer, format="PNG")
    mask_png_base64 = base64.b64encode(mask_buffer.getvalue()).decode("ascii")

    return {
        "regions": regions,
        "anomaly_pixels": anomaly_pixels,
        "total_pixels": total_pixels,
        "anomaly_area_fraction": anomaly_fraction,
        "mask_png_base64": mask_png_base64,
        "image_width": width,
        "image_height": height,
    }


@app.post("/api/v1/inspect")
async def inspect_image(
    file: UploadFile = File(..., description="One PNG, JPEG, or WebP inspection image."),
    component_category: str = Form(...),
    station: str = Form("station-01"),
) -> dict[str, Any]:
    """Inspect one frame. Image and inspection result are not persisted."""
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Semantic model is not installed. Add a validated checkpoint at "
            "models/forgeguard-semantic-best.pt and restart the API.",
        )
    if component_category not in COMPONENT_PROFILES:
        raise HTTPException(status_code=422, detail="Unsupported component profile.")
    if file.content_type not in IMAGE_TYPES:
        raise HTTPException(status_code=415, detail="Only PNG, JPEG, and WebP images are accepted.")

    try:
        contents = await file.read(MAX_IMAGE_BYTES + 1)
        if not contents:
            raise HTTPException(status_code=400, detail="The uploaded image is empty.")
        if len(contents) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="Image exceeds the configured upload size limit.")

        rgb_image, width, height = decode_image(contents)
        result = await run_in_threadpool(run_model, rgb_image)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Semantic inference failed: {}: {}".format(type(exc).__name__, exc),
        ) from exc
    finally:
        await file.close()

    verdict, decision_note = decide_verdict(result["anomaly_area_fraction"])

    return {
        "inspection_id": str(uuid.uuid4()),
        "inspected_at": datetime.now(timezone.utc).isoformat(),
        "component_category": component_category,
        "station": station[:80],
        "model_task": "semantic_segmentation",
        "verdict": verdict,
        "decision_note": decision_note,
        "regions": result["regions"],
        "region_count": len(result["regions"]),
        "anomaly_pixels": result["anomaly_pixels"],
        "total_pixels": result["total_pixels"],
        "anomaly_area_fraction": round(result["anomaly_area_fraction"], 8),
        "mask_png_base64": result["mask_png_base64"],
        "image_width": width,
        "image_height": height,
        "model_version": MODEL_VERSION,
        "model_file": MODEL_PATH.name,
        "decision_thresholds_configured": THRESHOLDS_CONFIGURED,
        "thresholds": {
            "pass_max_anomaly_fraction": PASS_MAX_FRACTION,
            "reject_min_anomaly_fraction": REJECT_MIN_FRACTION,
        },
        "persistence": "not_configured",
    }
