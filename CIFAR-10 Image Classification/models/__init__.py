"""Model factory and shared parameter counting utilities."""

from typing import Dict
import torch.nn as nn

from models.baseline_cnn import BaselineCNN
from models.residual_cnn import ResidualCNN


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts for a PyTorch model."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
    }


def build_model(model_name: str, num_classes: int = 10, dropout_rate: float = 0.3) -> nn.Module:
    """Instantiate a supported CIFAR-10 model by name ('baseline' or 'residual')."""
    normalized = model_name.strip().lower()
    if normalized == "baseline":
        return BaselineCNN(num_classes=num_classes, dropout_rate=dropout_rate)
    if normalized == "residual":
        return ResidualCNN(num_classes=num_classes, dropout_rate=dropout_rate)
    raise ValueError(f"Unsupported model '{model_name}'. Choose 'baseline' or 'residual'.")


__all__ = ["BaselineCNN", "ResidualCNN", "build_model", "count_parameters"]
