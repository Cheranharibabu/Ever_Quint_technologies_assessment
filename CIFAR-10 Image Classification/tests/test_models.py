"""Tests for BaselineCNN, ResidualBlock, and ResidualCNN architectures."""

import pytest
import torch

from models import BaselineCNN, ResidualCNN, build_model, count_parameters
from models.residual_block import ResidualBlock


def test_baseline_cnn_forward_and_params():
    model = BaselineCNN(num_classes=10, dropout_rate=0.3)
    x = torch.randn(8, 3, 32, 32)
    out = model(x)
    assert out.shape == (8, 10)
    assert not torch.isnan(out).any()

    params = count_parameters(model)
    assert params["total_params"] > 0
    assert params["trainable_params"] == params["total_params"]


def test_residual_block_identity_and_projection():
    # Identity shortcut case
    id_block = ResidualBlock(in_channels=32, out_channels=32, stride=1)
    assert id_block.uses_projection is False
    x_same = torch.randn(4, 32, 16, 16)
    y_same = id_block(x_same)
    assert y_same.shape == (4, 32, 16, 16)

    # Projection shortcut case (channel expansion + spatial downsampling)
    proj_block = ResidualBlock(in_channels=32, out_channels=64, stride=2)
    assert proj_block.uses_projection is True
    y_down = proj_block(x_same)
    assert y_down.shape == (4, 64, 8, 8)


def test_residual_cnn_forward_and_params():
    model = ResidualCNN(num_classes=10, dropout_rate=0.3)
    x = torch.randn(8, 3, 32, 32)
    out = model(x)
    assert out.shape == (8, 10)
    assert not torch.isnan(out).any()

    params = count_parameters(model)
    assert params["total_params"] > 0
    assert params["trainable_params"] == params["total_params"]


def test_build_model_factory():
    assert isinstance(build_model("baseline"), BaselineCNN)
    assert isinstance(build_model("residual"), ResidualCNN)
    with pytest.raises(ValueError):
        build_model("unknown_model")
