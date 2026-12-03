"""Tests for training loop, loss computation, resume functionality, and FastAPI validation."""

import io
from pathlib import Path
from fastapi import HTTPException, UploadFile
import pytest
from starlette.datastructures import Headers
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from app import health_check, predict_endpoint
from config import TrainingConfig
from models import build_model
from training.trainer import Trainer


def _make_synthetic_loaders(batch_size: int = 8):
    x_train = torch.randn(24, 3, 32, 32)
    y_train = torch.randint(0, 10, (24,))
    x_val = torch.randn(16, 3, 32, 32)
    y_val = torch.randint(0, 10, (16,))

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def test_loss_and_weight_update():
    model = build_model("residual")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    x = torch.randn(4, 3, 32, 32)
    y = torch.randint(0, 10, (4,))
    before = model.stem[0].weight.detach().clone()

    optimizer.zero_grad()
    loss = criterion(model(x), y)
    assert float(loss.item()) > 0.0
    loss.backward()
    optimizer.step()

    after = model.stem[0].weight.detach()
    assert not torch.equal(before, after)


def test_trainer_fit_and_resume(tmp_path: Path):
    train_loader, val_loader = _make_synthetic_loaders()
    config = TrainingConfig(
        epochs=2,
        batch_size=8,
        data_dir=tmp_path / "data",
        checkpoints_dir=tmp_path / "checkpoints",
        plots_dir=tmp_path / "plots",
        predictions_dir=tmp_path / "predictions",
        reports_dir=tmp_path / "reports",
    )
    config.ensure_directories()

    model = build_model("baseline")
    trainer = Trainer(model, "baseline", config, torch.device("cpu"))
    res = trainer.fit(train_loader, val_loader, resume=False)

    assert len(res["history"]["train_loss"]) == 2
    assert Path(res["latest_checkpoint"]).exists()
    assert Path(res["history_path"]).exists()

    # Resume to epoch 3
    config.epochs = 3
    resumed_model = build_model("baseline")
    resumed_trainer = Trainer(resumed_model, "baseline", config, torch.device("cpu"))
    res2 = resumed_trainer.fit(train_loader, val_loader, resume=True)
    assert len(res2["history"]["train_loss"]) == 3


def test_fastapi_health_and_validation():
    health = health_check()
    assert health["status"] == "ok"
    assert {"baseline", "residual", "general"}.issubset(set(health["supported_models"]))

    bad_upload = UploadFile(
        file=io.BytesIO(b"not_an_image"),
        filename="test.png",
        headers=Headers({"content-type": "image/png"}),
    )
    with pytest.raises(HTTPException) as exc_info:
        predict_endpoint(file=bad_upload, model="invalid")
    assert exc_info.value.status_code == 400

    bad_img_upload = UploadFile(
        file=io.BytesIO(b"not_an_image"),
        filename="test.png",
        headers=Headers({"content-type": "image/png"}),
    )
    with pytest.raises(HTTPException) as exc_info2:
        predict_endpoint(file=bad_img_upload, model="residual")
    assert exc_info2.value.status_code == 400
