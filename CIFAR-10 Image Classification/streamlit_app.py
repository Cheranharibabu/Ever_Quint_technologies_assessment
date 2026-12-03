"""Interactive Streamlit web application for CIFAR-10 and General (1,000-class) image classification."""

import io
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import httpx
from PIL import Image, UnidentifiedImageError
import streamlit as st

from config import TrainingConfig
from training.evaluate import predict_pil_image

MODEL_DISPLAY_TO_KEY: Dict[str, str] = {
    "General Classifier (All Animals & Objects)": "general",
    "Baseline CNN": "baseline",
    "Residual CNN": "residual",
}
MODEL_DESCRIPTIONS: Dict[str, str] = {
    "General Classifier (All Animals & Objects)": "ResNet-18 ImageNet (1,000 animals, breeds & objects at 224×224)",
    "Baseline CNN": "Custom CIFAR-10 CNN from scratch (83.09% CIFAR-10 test accuracy, 32×32)",
    "Residual CNN": "Custom CIFAR-10 Residual CNN from scratch (81.86% CIFAR-10 test accuracy, 32×32)",
}
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXTENSION_TO_MIME: Dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".bmp": "image/bmp",
    ".webp": "image/webp",
}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
DEFAULT_API_URL = os.environ.get("CIFAR10_API_URL", "http://127.0.0.1:8000")


def validate_and_open_image(file_bytes: bytes, filename: str) -> Image.Image:
    """Validate uploaded filename extension, byte size, and decode into an RGB PIL image."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext or 'unknown'}'. "
            f"Please upload one of: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )
    if not file_bytes:
        raise ValueError("The uploaded file is empty. Please choose a valid image.")
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("Uploaded file exceeds the 10 MB limit.")

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.load()
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The uploaded file is corrupted or not a valid image.") from exc


def prepare_model_input_preview(
    rgb_image: Image.Image,
    center_crop: bool = False,
    target_size: Tuple[int, int] = (32, 32),
) -> Tuple[Image.Image, bytes]:
    """Optionally center-crop to square and render the resized model input image + PNG bytes."""
    if center_crop:
        width, height = rgb_image.size
        side = min(width, height)
        left = (width - side) // 2
        top = (height - side) // 2
        prepared = rgb_image.crop((left, top, left + side, top + side))
    else:
        prepared = rgb_image

    model_input = prepared.resize(target_size, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    prepared.save(buf, format="PNG")
    return model_input, buf.getvalue()


def classify_image_bytes(
    file_bytes: bytes,
    filename: str,
    model_display_name: str,
    config: Optional[TrainingConfig] = None,
    api_url: str = DEFAULT_API_URL,
    center_crop: bool = False,
) -> Dict[str, Any]:
    """Validate image bytes and run classification via FastAPI /predict or local checkpoint fallback."""
    if model_display_name not in MODEL_DISPLAY_TO_KEY:
        raise ValueError(f"Unsupported model selection '{model_display_name}'.")

    model_key = MODEL_DISPLAY_TO_KEY[model_display_name]
    rgb_image = validate_and_open_image(file_bytes, filename)
    target_size = (224, 224) if model_key == "general" else (32, 32)
    model_input_preview, prepared_bytes = prepare_model_input_preview(
        rgb_image, center_crop=center_crop, target_size=target_size
    )
    upload_bytes = prepared_bytes if center_crop else file_bytes
    upload_name = f"{Path(filename).stem}_cropped.png" if center_crop else filename
    mime_type = "image/png" if center_crop else EXTENSION_TO_MIME.get(Path(filename).suffix.lower(), "image/png")

    start_time = time.perf_counter()

    # Reuse the existing FastAPI /predict endpoint when available
    if api_url:
        try:
            response = httpx.post(
                f"{api_url.rstrip('/')}/predict",
                params={"model": model_key},
                files={"file": (upload_name, upload_bytes, mime_type)},
                timeout=15.0,
            )
            if response.status_code == 200:
                payload = response.json()
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                return {
                    "model_display_name": model_display_name,
                    "model_key": payload.get("model", model_key),
                    "predicted_type": payload.get("predicted_type", payload["predicted_class"]),
                    "predicted_class": payload["predicted_class"],
                    "confidence": float(payload["confidence"]),
                    "top_3": payload["top_3"],
                    "execution_time_ms": float(payload.get("inference_time_ms", elapsed_ms)),
                    "source": "FastAPI (/predict)",
                    "rgb_image": rgb_image,
                    "model_input_32": model_input_preview,
                    "target_size": target_size,
                    "center_crop": center_crop,
                }
            detail = response.json().get("detail", response.text)
            raise RuntimeError(f"API error ({response.status_code}): {detail}")
        except (httpx.ConnectError, httpx.TimeoutException):
            # Fall back seamlessly to shared predict_pil_image helper when FastAPI server is offline
            pass

    cfg = config or TrainingConfig()
    eval_image = Image.open(io.BytesIO(upload_bytes)).convert("RGB") if center_crop else rgb_image
    result = predict_pil_image(model_key, eval_image, cfg, checkpoint_type="best")
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    return {
        "model_display_name": model_display_name,
        "model_key": result["model"],
        "predicted_type": result.get("predicted_type", result["predicted_class"]),
        "predicted_class": result["predicted_class"],
        "confidence": float(result["confidence"]),
        "top_3": result["top_3"],
        "execution_time_ms": round(elapsed_ms, 2),
        "source": "Local Checkpoint",
        "rgb_image": rgb_image,
        "model_input_32": model_input_preview,
        "target_size": target_size,
        "center_crop": center_crop,
    }


def _reset_uploader_state() -> None:
    """Clear current prediction state and bump uploader key to upload another image."""
    st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1
    st.session_state.pop("last_prediction", None)


def main() -> None:
    """Render the Streamlit image classifier interface."""
    st.set_page_config(
        page_title="CIFAR-10 Image Classifier",
        page_icon="🖼️",
        layout="centered",
    )

    st.title("CIFAR-10 Image Classifier")
    st.markdown(
        "Upload any photo from your computer, select a CNN model, "
        "and click **Predict** to identify the animal or object."
    )

    if "uploader_key" not in st.session_state:
        st.session_state["uploader_key"] = 0

    col_model, col_reset = st.columns([3, 1])
    with col_model:
        selected_model = st.selectbox(
            "Select CNN Model",
            options=list(MODEL_DISPLAY_TO_KEY.keys()),
            index=0,
            help="Use General Classifier for any real-world animal or object, or choose Baseline/Residual CNN for CIFAR-10.",
        )
        st.caption(MODEL_DESCRIPTIONS[selected_model])
    with col_reset:
        st.write("")
        st.write("")
        st.button("Upload another image", on_click=_reset_uploader_state, use_container_width=True)

    uploaded_file = st.file_uploader(
        "Upload an image (JPG, JPEG, PNG, BMP, WEBP — max 10 MB)",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key=f"uploader_{st.session_state['uploader_key']}",
    )

    if uploaded_file is None:
        st.info("No image uploaded yet. Upload any JPG, PNG, BMP, or WEBP photo above to get started.")
        return

    file_bytes = uploaded_file.getvalue()
    try:
        preview_rgb = validate_and_open_image(file_bytes, uploaded_file.name)
    except ValueError as exc:
        st.error(str(exc))
        return

    model_key = MODEL_DISPLAY_TO_KEY[selected_model]
    target_size = (224, 224) if model_key == "general" else (32, 32)

    st.subheader("Uploaded Image Preview")
    if model_key == "general":
        center_crop = False
        st.image(
            preview_rgb,
            caption=f"{uploaded_file.name} ({preview_rgb.size[0]}×{preview_rgb.size[1]} RGB)",
            width=300,
        )
    else:
        center_crop = st.checkbox(
            "Center-crop to square before resizing to 32×32 (prevents aspect-ratio distortion on wide/tall photos)",
            value=False,
        )
        preview_resized, _ = prepare_model_input_preview(
            preview_rgb, center_crop=center_crop, target_size=target_size
        )
        prev_col1, prev_col2 = st.columns(2)
        with prev_col1:
            st.image(
                preview_rgb,
                caption=f"{uploaded_file.name} ({preview_rgb.size[0]}×{preview_rgb.size[1]} RGB)",
                use_container_width=True,
            )
        with prev_col2:
            st.image(
                preview_resized.resize((192, 192), Image.Resampling.NEAREST),
                caption="Actual 32×32 CNN Input (upscaled for view)",
                use_container_width=True,
            )

    if st.button("Predict", type="primary", use_container_width=True):
        with st.spinner(f"Running {selected_model} inference..."):
            try:
                prediction = classify_image_bytes(
                    file_bytes=file_bytes,
                    filename=uploaded_file.name,
                    model_display_name=selected_model,
                    center_crop=center_crop,
                )
                st.session_state["last_prediction"] = prediction
            except (ValueError, FileNotFoundError, RuntimeError) as exc:
                st.error(f"Prediction failed: {exc}")
                return

    prediction = st.session_state.get("last_prediction")
    if prediction:
        st.divider()
        st.subheader("Prediction Results")

        res_img_col, res_meta_col = st.columns([1, 2])
        with res_img_col:
            st.image(prediction["rgb_image"], caption="Evaluated Image (RGB)", use_container_width=True)
            if prediction["model_key"] != "general":
                st.image(
                    prediction["model_input_32"].resize((160, 160), Image.Resampling.NEAREST),
                    caption="32×32 Model Input",
                    use_container_width=True,
                )
        with res_meta_col:
            pred_type = prediction.get("predicted_type", prediction["predicted_class"])
            pred_cls = prediction["predicted_class"]
            if pred_type != pred_cls:
                type_col, cls_col = st.columns(2)
                with type_col:
                    st.metric("Type", pred_type)
                with cls_col:
                    st.metric("Specific Class / Breed", pred_cls)
            else:
                st.metric("Predicted Class", pred_cls)
            st.metric("Confidence", f"{prediction['confidence'] * 100:.2f}%")
            st.write(f"**Model:** {prediction['model_display_name']}")
            st.write(f"**Execution Time:** {prediction['execution_time_ms']:.2f} ms")
            st.caption(f"Inference backend: {prediction['source']}")

        st.markdown("**Top 3 Predicted Classes**")
        for rank, entry in enumerate(prediction["top_3"], start=1):
            cls_name = entry["class"]
            entry_type = entry.get("type")
            label_text = f"**{cls_name}** ({entry_type})" if entry_type and entry_type != cls_name else f"**{cls_name}**"
            score = float(entry["confidence"])
            st.write(f"{rank}. {label_text} — {score * 100:.2f}%")
            st.progress(min(max(score, 0.0), 1.0))

        st.info(
            "Note: Softmax scores represent the model's relative confidence across its trained "
            "categories—they are not calibrated probabilities or a guarantee of correctness."
        )


if __name__ == "__main__":
    main()
