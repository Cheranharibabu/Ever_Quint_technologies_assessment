"""Optional FastAPI inference application for CIFAR-10 image classification."""

import io
import time
from typing import Any, Dict

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from config import CIFAR10_CLASSES, TrainingConfig
from training.evaluate import predict_pil_image

app = FastAPI(
    title="CIFAR-10 Image Classification API",
    description="Upload an RGB image to classify it into one of the 10 CIFAR-10 categories using trained Baseline or Residual CNN models.",
    version="1.0.0",
)

ALLOWED_MODELS = {"baseline", "residual", "general"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp", "image/bmp"}
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB limit


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Return service health and supported classification models."""
    return {
        "status": "ok",
        "supported_models": sorted(ALLOWED_MODELS),
        "classes": list(CIFAR10_CLASSES),
        "general_classes_count": 1000,
    }


@app.post("/predict")
def predict_endpoint(
    file: UploadFile = File(..., description="Image file (PNG, JPEG, BMP, WEBP)"),
    model: str = Query(
        "baseline",
        description="Model architecture: 'general' (1,000 animals & objects), 'baseline' (CIFAR-10, 83.09%), or 'residual' (CIFAR-10, 81.86%)",
    ),
) -> Dict[str, Any]:
    """Validate an uploaded image and return predicted CIFAR-10 class and confidence."""
    model_name = model.strip().lower()
    if model_name not in ALLOWED_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model '{model}'. Choose one of: {sorted(ALLOWED_MODELS)}.",
        )

    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported content type '{file.content_type}'. Upload a JPEG, PNG, BMP, or WEBP image.",
        )

    raw_bytes = file.file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded image exceeds 10 MB size limit.")

    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc

    config = TrainingConfig()
    start_time = time.perf_counter()
    try:
        result = predict_pil_image(model_name, pil_img, config, checkpoint_type="best")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    return {
        "filename": file.filename,
        "model": result["model"],
        "predicted_type": result.get("predicted_type", result["predicted_class"]),
        "predicted_class": result["predicted_class"],
        "confidence": result["confidence"],
        "top_3": result["top_3"],
        "inference_time_ms": round(elapsed_ms, 2),
    }
