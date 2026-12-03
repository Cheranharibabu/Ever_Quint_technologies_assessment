"""Image preprocessing, data augmentation, and unnormalization helpers for CIFAR-10.

Preprocessing rationale:
- Training split receives lightweight spatial augmentation (RandomCrop with 4px reflection/zero
  padding and RandomHorizontalFlip) so the CNN learns translation and left-right invariance
  without altering semantic labels (an airplane flipped horizontally is still an airplane).
- Validation and test splits use strictly deterministic transforms (ToTensor + Normalize)
  so evaluation metrics are consistent and reproducible.
- Channel-wise normalization subtracts CIFAR-10 training mean (0.4914, 0.4822, 0.4465) and
  divides by channel std (0.2470, 0.2435, 0.2616) to zero-center inputs and equalize scale
  across RGB channels, stabilizing gradient flow during optimization.
"""

from typing import Tuple
import torch
from torchvision import transforms

from config import CIFAR10_MEAN, CIFAR10_STD, IMAGE_SIZE


def get_train_transforms(
    mean: Tuple[float, float, float] = CIFAR10_MEAN,
    std: Tuple[float, float, float] = CIFAR10_STD,
) -> transforms.Compose:
    """Build stochastic data augmentation and normalization pipeline for training."""
    return transforms.Compose(
        [
            transforms.RandomCrop(IMAGE_SIZE[0], padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def get_eval_transforms(
    mean: Tuple[float, float, float] = CIFAR10_MEAN,
    std: Tuple[float, float, float] = CIFAR10_STD,
) -> transforms.Compose:
    """Build deterministic preprocessing pipeline for validation, testing, and inference."""
    return transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def get_inference_transforms(
    mean: Tuple[float, float, float] = CIFAR10_MEAN,
    std: Tuple[float, float, float] = CIFAR10_STD,
) -> transforms.Compose:
    """Build preprocessing pipeline for arbitrary external RGB images during inference."""
    return transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def denormalize_image(
    tensor: torch.Tensor,
    mean: Tuple[float, float, float] = CIFAR10_MEAN,
    std: Tuple[float, float, float] = CIFAR10_STD,
) -> torch.Tensor:
    """Invert channel-wise normalization for visualization (clamped to [0, 1]).

    Args:
        tensor: Image tensor of shape [C, H, W] or [B, C, H, W].
        mean: Channel-wise mean used during normalization.
        std: Channel-wise standard deviation used during normalization.

    Returns:
        Denormalized tensor in [0, 1] range with the same shape as input.
    """
    mean_t = torch.tensor(mean, dtype=tensor.dtype, device=tensor.device)
    std_t = torch.tensor(std, dtype=tensor.dtype, device=tensor.device)

    if tensor.ndim == 3:
        mean_t = mean_t.view(-1, 1, 1)
        std_t = std_t.view(-1, 1, 1)
    elif tensor.ndim == 4:
        mean_t = mean_t.view(1, -1, 1, 1)
        std_t = std_t.view(1, -1, 1, 1)
    else:
        raise ValueError(f"Expected 3D or 4D tensor, got shape {tuple(tensor.shape)}")

    return torch.clamp(tensor * std_t + mean_t, 0.0, 1.0)
