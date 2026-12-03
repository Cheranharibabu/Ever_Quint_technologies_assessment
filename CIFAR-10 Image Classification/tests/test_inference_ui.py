"""Tests for image upload validation, RGB preprocessing, and Streamlit/API prediction."""

import io
from pathlib import Path

from PIL import Image
import pytest
import torch

from config import CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD, TrainingConfig
from streamlit_app import classify_image_bytes, prepare_model_input_preview, validate_and_open_image
from training.checkpoint import get_checkpoint_paths
from utils.imagenet_labels import get_imagenet_general_type
from utils.transforms import get_eval_transforms, get_inference_transforms


def _pil_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_upload_validation_and_invalid_images():
    with pytest.raises(ValueError, match="Unsupported file format"):
        validate_and_open_image(b"abc", "notes.txt")

    with pytest.raises(ValueError, match="empty"):
        validate_and_open_image(b"", "photo.png")

    with pytest.raises(ValueError, match="corrupted"):
        validate_and_open_image(b"not_an_image_payload", "broken.jpg")


def test_rgb_conversion_from_rgba_and_grayscale():
    rgba_img = Image.new("RGBA", (64, 48), color=(120, 80, 200, 128))
    converted_rgba = validate_and_open_image(_pil_to_bytes(rgba_img, "PNG"), "alpha.png")
    assert converted_rgba.mode == "RGB"
    assert converted_rgba.size == (64, 48)

    gray_img = Image.new("L", (40, 40), color=128)
    converted_gray = validate_and_open_image(_pil_to_bytes(gray_img, "PNG"), "gray.png")
    assert converted_gray.mode == "RGB"


def test_inference_preprocessing_matches_eval_pipeline():
    img = Image.new("RGB", (96, 64), color=(100, 150, 200))
    eval_tensor = get_eval_transforms()(img)
    inf_tensor = get_inference_transforms()(img)

    assert inf_tensor.shape == (3, 32, 32)
    assert inf_tensor.dtype == torch.float32
    assert torch.allclose(eval_tensor, inf_tensor)

    # Verify CIFAR-10 normalization math on constant pixel values
    expected_r = (100.0 / 255.0 - CIFAR10_MEAN[0]) / CIFAR10_STD[0]
    assert float(inf_tensor[0, 0, 0]) == pytest.approx(expected_r, abs=1e-4)


def test_prediction_with_saved_baseline_and_residual_checkpoints():
    cfg = TrainingConfig()
    baseline_ckpt, _, _ = get_checkpoint_paths(cfg.checkpoints_dir, "baseline")
    residual_ckpt, _, _ = get_checkpoint_paths(cfg.checkpoints_dir, "residual")
    if not baseline_ckpt.exists() or not residual_ckpt.exists():
        pytest.skip("Trained checkpoints not available on disk.")

    sample_path = Path("sample.jpg")
    if sample_path.exists():
        img_bytes = sample_path.read_bytes()
        filename = "sample.jpg"
    else:
        img_bytes = _pil_to_bytes(Image.new("RGB", (48, 48), color=(50, 100, 150)), "JPEG")
        filename = "synthetic.jpg"

    for display_name, expected_key in (("Baseline CNN", "baseline"), ("Residual CNN", "residual")):
        res = classify_image_bytes(
            file_bytes=img_bytes,
            filename=filename,
            model_display_name=display_name,
            config=cfg,
            api_url="",  # Test local checkpoint path directly without network socket calls
        )
        assert set(res.keys()) >= {
            "model_display_name",
            "model_key",
            "predicted_class",
            "confidence",
            "top_3",
            "execution_time_ms",
            "source",
            "rgb_image",
        }
        assert res["model_key"] == expected_key
        assert res["predicted_class"] in CIFAR10_CLASSES
        assert 0.0 <= res["confidence"] <= 1.0
        assert len(res["top_3"]) == 3
        assert res["execution_time_ms"] >= 0.0
        assert res["rgb_image"].mode == "RGB"
        assert res["model_input_32"].size == (32, 32)


def test_center_crop_option_preserves_square_32x32_input():
    wide_img = Image.new("RGB", (120, 60), color=(40, 120, 200))
    preview_32, cropped_bytes = prepare_model_input_preview(wide_img, center_crop=True)
    assert preview_32.size == (32, 32)
    with Image.open(io.BytesIO(cropped_bytes)) as cropped_pil:
        assert cropped_pil.size == (60, 60)

    cfg = TrainingConfig()
    baseline_ckpt, _, _ = get_checkpoint_paths(cfg.checkpoints_dir, "baseline")
    if not baseline_ckpt.exists():
        pytest.skip("Trained checkpoint not available on disk.")

    res = classify_image_bytes(
        file_bytes=_pil_to_bytes(wide_img, "PNG"),
        filename="wide.png",
        model_display_name="Baseline CNN",
        config=cfg,
        api_url="",
        center_crop=True,
    )
    assert res["center_crop"] is True
    assert res["predicted_class"] in CIFAR10_CLASSES
    assert res["model_input_32"].size == (32, 32)


def test_general_classifier_predicts_imagenet_classes():
    cfg = TrainingConfig()
    general_ckpt = Path(cfg.checkpoints_dir) / "general" / "resnet18_imagenet.pth"
    if not general_ckpt.exists():
        pytest.skip("General ResNet-18 weights not cached locally.")

    sample_path = Path("sample.jpg")
    img_bytes = (
        sample_path.read_bytes()
        if sample_path.exists()
        else _pil_to_bytes(Image.new("RGB", (224, 224), color=(120, 90, 60)), "JPEG")
    )

    res = classify_image_bytes(
        file_bytes=img_bytes,
        filename="sample.jpg",
        model_display_name="General Classifier (All Animals & Objects)",
        config=cfg,
        api_url="",
    )
    assert res["model_key"] == "general"
    assert isinstance(res["predicted_class"], str) and len(res["predicted_class"]) > 0
    assert isinstance(res["predicted_type"], str) and len(res["predicted_type"]) > 0
    assert 0.0 <= res["confidence"] <= 1.0
    assert len(res["top_3"]) == 3
    assert res["target_size"] == (224, 224)


def test_imagenet_general_type_mapping():
    assert get_imagenet_general_type(373) == "Monkey"  # macaque
    assert get_imagenet_general_type(207) == "Dog"     # golden retriever
    assert get_imagenet_general_type(285) == "Cat"     # Egyptian cat
    assert get_imagenet_general_type(948) == "Fruit"   # Granny Smith
    assert get_imagenet_general_type(620) == "Electronics"  # laptop


def test_general_classifier_caches_and_includes_type_fields():
    cfg = TrainingConfig()
    general_ckpt = Path(cfg.checkpoints_dir) / "general" / "resnet18_imagenet.pth"
    if not general_ckpt.exists():
        pytest.skip("General ResNet-18 weights not cached locally.")

    from training.evaluate import predict_general_pil_image

    img = Image.new("RGB", (224, 224), color=(180, 140, 100))
    out = predict_general_pil_image(img, cfg)
    assert out["model"] == "general"
    assert "predicted_type" in out and isinstance(out["predicted_type"], str)
    assert all("type" in entry and "class" in entry and "confidence" in entry for entry in out["top_3"])


def test_general_classifier_handles_low_res_cifar10_horse():
    cfg = TrainingConfig()
    cifar_dir = cfg.data_dir / "cifar-10-batches-py"
    baseline_ckpt, _, _ = get_checkpoint_paths(cfg.checkpoints_dir, "baseline")
    if not cifar_dir.exists() or not baseline_ckpt.exists():
        pytest.skip("CIFAR-10 or trained checkpoints not available.")

    from torchvision.datasets import CIFAR10
    from training.evaluate import predict_general_pil_image

    ds = CIFAR10(root=str(cfg.data_dir), train=False, download=False)
    horse_img, _ = ds[13]  # CIFAR-10 Horse test sample
    out_32 = predict_general_pil_image(horse_img, cfg)
    assert out_32["predicted_class"] == "Horse"

    # Also verify upscaled pixelated 32x32 image rescues cleanly to Horse
    upscaled = horse_img.resize((224, 224), Image.Resampling.NEAREST)
    out_up = predict_general_pil_image(upscaled, cfg)
    assert out_up["predicted_type"] == "Horse"

    # Verify JPEG-upscaled CIFAR-10 Dog thumbnail predicts Dog (never false Human)
    dog_img, _ = ds[16]
    buf = io.BytesIO()
    dog_img.resize((224, 224), Image.Resampling.NEAREST).save(buf, format="JPEG", quality=85)
    with Image.open(buf) as jpeg_dog:
        out_dog = predict_general_pil_image(jpeg_dog, cfg)
    assert out_dog["predicted_type"] == "Dog"
