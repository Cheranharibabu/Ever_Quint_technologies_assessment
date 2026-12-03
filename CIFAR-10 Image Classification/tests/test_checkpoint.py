"""Tests for checkpoint saving, loading, and single-image prediction."""

from pathlib import Path
import numpy as np
from PIL import Image
import pytest
import torch

from config import CIFAR10_CLASSES, TrainingConfig
from models import build_model
from training.checkpoint import get_checkpoint_paths, load_checkpoint, save_checkpoint
from training.evaluate import predict_pil_image


def test_checkpoint_save_and_load_roundtrip(tmp_path: Path):
    model = build_model("residual")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)

    ckpt_path = tmp_path / "residual_best.pth"
    history = {"train_loss": [1.5], "val_acc": [0.45]}

    save_checkpoint(
        filepath=ckpt_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=3,
        best_val_acc=0.45,
        history=history,
        model_name="residual",
    )
    assert ckpt_path.exists()

    loaded_model = build_model("residual")
    loaded_opt = torch.optim.AdamW(loaded_model.parameters(), lr=1e-3)
    loaded_sched = torch.optim.lr_scheduler.CosineAnnealingLR(loaded_opt, T_max=5)

    ckpt = load_checkpoint(ckpt_path, loaded_model, loaded_opt, loaded_sched, device=torch.device("cpu"))
    assert ckpt["epoch"] == 3
    assert ckpt["best_val_acc"] == pytest.approx(0.45)
    assert ckpt["history"] == history

    for p1, p2 in zip(model.parameters(), loaded_model.parameters()):
        assert torch.allclose(p1, p2)


def test_load_missing_checkpoint_raises(tmp_path: Path):
    model = build_model("baseline")
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pth", model)


def test_predict_pil_image_with_saved_checkpoint(tmp_path: Path):
    config = TrainingConfig(checkpoints_dir=tmp_path / "checkpoints")
    best_path, _, _ = get_checkpoint_paths(config.checkpoints_dir, "residual")

    model = build_model("residual")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    save_checkpoint(
        filepath=best_path,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        epoch=1,
        best_val_acc=0.1,
        history={"train_loss": [2.3]},
        model_name="residual",
    )

    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    pil_img = Image.fromarray(arr)
    result = predict_pil_image("residual", pil_img, config, checkpoint_type="best")

    assert result["predicted_class"] in CIFAR10_CLASSES
    assert 0.0 <= result["confidence"] <= 1.0
    assert len(result["top_3"]) == 3
