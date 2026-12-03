"""Tests for CIFAR-10 transformations, splitting, and DataLoader pipeline."""

import torch
from torchvision.datasets import FakeData

from config import CIFAR10_CLASSES, DATA_DIR
from utils.dataset import (
    compute_class_distribution,
    create_dataloaders,
    validate_dataset_pipeline,
)
from utils.transforms import (
    denormalize_image,
    get_eval_transforms,
    get_inference_transforms,
    get_train_transforms,
)


def test_transforms_output_shapes_and_denormalization():
    from PIL import Image
    import numpy as np

    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, size=(40, 40, 3), dtype=np.uint8)
    pil_img = Image.fromarray(arr)

    train_tf = get_train_transforms()
    eval_tf = get_eval_transforms()
    inf_tf = get_inference_transforms()

    # Train transform expects 32x32 or crops to 32x32
    pil_32 = pil_img.resize((32, 32))
    t_train = train_tf(pil_32)
    t_eval = eval_tf(pil_img)
    t_inf = inf_tf(pil_img)

    assert t_train.shape == (3, 32, 32)
    assert t_eval.shape == (3, 32, 32)
    assert t_inf.shape == (3, 32, 32)

    denorm = denormalize_image(t_eval)
    assert denorm.shape == (3, 32, 32)
    assert float(denorm.min()) >= 0.0
    assert float(denorm.max()) <= 1.0


def test_class_distribution_on_synthetic_dataset():
    ds = FakeData(
        size=50,
        image_size=(3, 32, 32),
        num_classes=len(CIFAR10_CLASSES),
        transform=get_eval_transforms(),
    )
    dist = compute_class_distribution(ds)
    assert set(dist.keys()) == set(CIFAR10_CLASSES)
    assert sum(dist.values()) == 50


def test_real_cifar10_pipeline_if_present():
    cifar_folder = DATA_DIR / "cifar-10-batches-py"
    if not cifar_folder.exists():
        # Download happens in main training/pipeline validation; skip offline unit check if absent
        return

    loaders = create_dataloaders(
        data_dir=DATA_DIR,
        batch_size=32,
        val_split=0.1,
        seed=42,
        num_workers=0,
        download=False,
    )
    stats = validate_dataset_pipeline(loaders)
    assert stats["train_size"] == 45000
    assert stats["val_size"] == 5000
    assert stats["test_size"] == 10000
    assert stats["train_batch_shape"] == (32, 3, 32, 32)
    assert stats["train_label_shape"] == (32,)
