"""CIFAR-10 dataset loading, reproducible train/val splitting, and validation helpers."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

from config import CIFAR10_CLASSES, DATA_DIR
from utils.transforms import get_eval_transforms, get_train_transforms


@dataclass
class CIFAR10DataLoaders:
    """Container holding train, validation, and test DataLoaders and dataset metadata."""

    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    train_size: int
    val_size: int
    test_size: int
    class_names: Tuple[str, ...] = CIFAR10_CLASSES


def get_cifar10_datasets(
    data_dir: Path = DATA_DIR,
    val_split: float = 0.1,
    seed: int = 42,
    download: bool = True,
) -> Tuple[Subset, Subset, CIFAR10]:
    """Load CIFAR-10 with separate train/val transforms and a reproducible split.

    Args:
        data_dir: Root directory where CIFAR-10 files are stored or downloaded.
        val_split: Fraction of the 50,000 training images reserved for validation.
        seed: Random seed for reproducible train/validation index permutation.
        download: Whether to download CIFAR-10 automatically if missing.

    Returns:
        Tuple of (train_subset, val_subset, test_dataset).
    """
    if not (0.0 < val_split < 1.0):
        raise ValueError(f"val_split must be between 0 and 1, got {val_split}")

    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    # Create two instances pointing to the same underlying files so that
    # training uses stochastic augmentation while validation remains deterministic.
    train_full = CIFAR10(
        root=str(data_path),
        train=True,
        download=download,
        transform=get_train_transforms(),
    )
    val_full = CIFAR10(
        root=str(data_path),
        train=True,
        download=False,
        transform=get_eval_transforms(),
    )
    test_dataset = CIFAR10(
        root=str(data_path),
        train=False,
        download=download,
        transform=get_eval_transforms(),
    )

    total_train = len(train_full)
    val_size = int(total_train * val_split)
    train_size = total_train - val_size

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(total_train, generator=generator).tolist()
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_subset = Subset(train_full, train_indices)
    val_subset = Subset(val_full, val_indices)
    return train_subset, val_subset, test_dataset


def create_dataloaders(
    data_dir: Path = DATA_DIR,
    batch_size: int = 128,
    val_split: float = 0.1,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = True,
    download: bool = True,
) -> CIFAR10DataLoaders:
    """Build train, validation, and test DataLoaders for CIFAR-10."""
    train_subset, val_subset, test_dataset = get_cifar10_datasets(
        data_dir=data_dir,
        val_split=val_split,
        seed=seed,
        download=download,
    )

    use_pin_memory = bool(pin_memory and torch.cuda.is_available())

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )

    return CIFAR10DataLoaders(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_size=len(train_subset),
        val_size=len(val_subset),
        test_size=len(test_dataset),
    )


def compute_class_distribution(dataset) -> Dict[str, int]:
    """Count samples per CIFAR-10 class for a CIFAR10 dataset or Subset."""
    if isinstance(dataset, Subset):
        targets = [dataset.dataset.targets[i] for i in dataset.indices]
    elif hasattr(dataset, "targets"):
        targets = list(dataset.targets)
    else:
        targets = [int(label) for _, label in dataset]

    counts = Counter(targets)
    return {CIFAR10_CLASSES[idx]: counts.get(idx, 0) for idx in range(len(CIFAR10_CLASSES))}


def validate_dataset_pipeline(loaders: CIFAR10DataLoaders) -> Dict[str, object]:
    """Inspect and validate dataset sizes, tensor shapes, and class distributions."""
    images, labels = next(iter(loaders.train_loader))
    val_images, val_labels = next(iter(loaders.val_loader))
    test_images, test_labels = next(iter(loaders.test_loader))

    if images.ndim != 4 or images.shape[1:] != (3, 32, 32):
        raise AssertionError(f"Unexpected train image batch shape: {tuple(images.shape)}")
    if labels.ndim != 1 or labels.shape[0] != images.shape[0]:
        raise AssertionError(f"Unexpected train label batch shape: {tuple(labels.shape)}")

    return {
        "train_size": loaders.train_size,
        "val_size": loaders.val_size,
        "test_size": loaders.test_size,
        "train_batch_shape": tuple(images.shape),
        "train_label_shape": tuple(labels.shape),
        "val_batch_shape": tuple(val_images.shape),
        "test_batch_shape": tuple(test_images.shape),
        "image_dtype": str(images.dtype),
        "label_dtype": str(labels.dtype),
        "train_distribution": compute_class_distribution(loaders.train_loader.dataset),
        "val_distribution": compute_class_distribution(loaders.val_loader.dataset),
        "test_distribution": compute_class_distribution(loaders.test_loader.dataset),
    }


def extract_sample_batch(loader: DataLoader, num_samples: int = 16) -> Tuple[torch.Tensor, List[int]]:
    """Fetch up to num_samples images and labels from a DataLoader."""
    images, labels = next(iter(loader))
    count = min(num_samples, images.size(0))
    return images[:count], labels[:count].tolist()
