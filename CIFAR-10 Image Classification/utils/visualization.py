"""Visualization utilities for dataset samples, training curves, confusion matrices, and predictions."""

import os
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cifar10_mpl_cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import CIFAR10_CLASSES
from utils.transforms import denormalize_image


def _tensor_to_display_image(image_tensor: torch.Tensor) -> np.ndarray:
    """Convert normalized [C, H, W] tensor into HxWxC numpy array in [0, 1]."""
    denorm = denormalize_image(image_tensor.detach().cpu())
    return denorm.permute(1, 2, 0).numpy()


def plot_sample_grid(
    images: torch.Tensor,
    labels: Sequence[int],
    output_path: Path,
    class_names: Sequence[str] = CIFAR10_CLASSES,
    title: str = "CIFAR-10 Sample Images",
    nrow: int = 4,
) -> Path:
    """Save a grid of dataset images with their ground-truth class names."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = len(images)
    cols = min(nrow, count)
    rows = int(np.ceil(count / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.6))
    axes_arr = np.atleast_1d(axes).ravel()

    for idx in range(len(axes_arr)):
        ax = axes_arr[idx]
        ax.axis("off")
        if idx < count:
            img_np = _tensor_to_display_image(images[idx])
            ax.imshow(img_np)
            ax.set_title(class_names[int(labels[idx])], fontsize=10, fontweight="bold")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_training_curves(
    history: Dict[str, List[float]],
    model_label: str,
    loss_plot_path: Path,
    acc_plot_path: Path,
) -> Tuple[Path, Path]:
    """Generate separate training/validation loss and accuracy curves."""
    epochs = list(range(1, len(history["train_loss"]) + 1))

    loss_plot_path = Path(loss_plot_path)
    acc_plot_path = Path(acc_plot_path)
    loss_plot_path.parent.mkdir(parents=True, exist_ok=True)
    acc_plot_path.parent.mkdir(parents=True, exist_ok=True)

    # Loss curve
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["train_loss"], marker="o", linewidth=2, label="Train Loss")
    ax.plot(epochs, history["val_loss"], marker="s", linewidth=2, label="Validation Loss")
    ax.set_title(f"{model_label} - Training & Validation Loss", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    fig.savefig(loss_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Accuracy curve
    fig, ax = plt.subplots(figsize=(8, 5))
    train_acc_pct = [v * 100.0 for v in history["train_acc"]]
    val_acc_pct = [v * 100.0 for v in history["val_acc"]]
    ax.plot(epochs, train_acc_pct, marker="o", linewidth=2, label="Train Accuracy")
    ax.plot(epochs, val_acc_pct, marker="s", linewidth=2, label="Validation Accuracy")
    ax.set_title(f"{model_label} - Training & Validation Accuracy", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    fig.savefig(acc_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return loss_plot_path, acc_plot_path


def plot_confusion_matrix(
    cm: np.ndarray,
    output_path: Path,
    model_label: str,
    class_names: Sequence[str] = CIFAR10_CLASSES,
) -> Path:
    """Plot and save an annotated confusion matrix heatmap."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cm_arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="Actual Class",
        xlabel="Predicted Class",
        title=f"{model_label} - Test Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm_arr.max() / 2.0 if cm_arr.size else 0.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(
                j,
                i,
                format(cm_arr[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm_arr[i, j] > thresh else "black",
                fontsize=8,
            )

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_prediction_samples(
    samples: List[Dict[str, object]],
    output_path: Path,
    title: str,
    class_names: Sequence[str] = CIFAR10_CLASSES,
    cols: int = 4,
) -> Path:
    """Save a grid of correctly or incorrectly classified images with labels and confidence."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = len(samples)
    if count == 0:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No samples available", ha="center", va="center")
        ax.axis("off")
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return output_path

    cols = min(cols, count)
    rows = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 3.0))
    axes_arr = np.atleast_1d(axes).ravel()

    for idx in range(len(axes_arr)):
        ax = axes_arr[idx]
        ax.axis("off")
        if idx < count:
            item = samples[idx]
            img_np = _tensor_to_display_image(item["image"])
            true_cls = class_names[int(item["true_label"])]
            pred_cls = class_names[int(item["pred_label"])]
            conf = float(item["confidence"]) * 100.0
            is_correct = int(item["true_label"]) == int(item["pred_label"])
            color = "darkgreen" if is_correct else "crimson"

            ax.imshow(img_np)
            ax.set_title(
                f"Actual: {true_cls}\nPred: {pred_cls} ({conf:.1f}%)",
                fontsize=9,
                color=color,
                fontweight="bold",
            )

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_model_comparison(
    baseline_history: Dict[str, List[float]],
    residual_history: Dict[str, List[float]],
    baseline_eval: Dict[str, object],
    residual_eval: Dict[str, object],
    acc_plot_path: Path,
    loss_plot_path: Path,
    per_class_plot_path: Path,
) -> Tuple[Path, Path, Path]:
    """Generate comparison plots for accuracy, loss, and per-class accuracy."""
    acc_plot_path = Path(acc_plot_path)
    loss_plot_path = Path(loss_plot_path)
    per_class_plot_path = Path(per_class_plot_path)
    acc_plot_path.parent.mkdir(parents=True, exist_ok=True)

    b_epochs = list(range(1, len(baseline_history["val_acc"]) + 1))
    r_epochs = list(range(1, len(residual_history["val_acc"]) + 1))

    # 1. Accuracy comparison (validation curve + test accuracy marker)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(
        b_epochs,
        [v * 100.0 for v in baseline_history["val_acc"]],
        marker="o",
        linewidth=2,
        label=f"Baseline CNN Val (Test: {baseline_eval['accuracy']*100:.2f}%)",
    )
    ax.plot(
        r_epochs,
        [v * 100.0 for v in residual_history["val_acc"]],
        marker="s",
        linewidth=2,
        label=f"Residual CNN Val (Test: {residual_eval['accuracy']*100:.2f}%)",
    )
    ax.set_title("Baseline CNN vs Residual CNN - Validation Accuracy", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    fig.savefig(acc_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Loss comparison
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(
        b_epochs,
        baseline_history["val_loss"],
        marker="o",
        linewidth=2,
        label=f"Baseline CNN Val (Test Loss: {baseline_eval['test_loss']:.4f})",
    )
    ax.plot(
        r_epochs,
        residual_history["val_loss"],
        marker="s",
        linewidth=2,
        label=f"Residual CNN Val (Test Loss: {residual_eval['test_loss']:.4f})",
    )
    ax.set_title("Baseline CNN vs Residual CNN - Validation Loss", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    fig.savefig(loss_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Per-class accuracy comparison bar chart
    classes = list(CIFAR10_CLASSES)
    b_cls_acc = [baseline_eval["per_class"][c]["accuracy"] * 100.0 for c in classes]
    r_cls_acc = [residual_eval["per_class"][c]["accuracy"] * 100.0 for c in classes]

    x = np.arange(len(classes))
    width = 0.36
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - width / 2, b_cls_acc, width, label="Baseline CNN")
    ax.bar(x + width / 2, r_cls_acc, width, label="Residual CNN")
    ax.set_title("Per-Class Test Accuracy: Baseline CNN vs Residual CNN", fontsize=13, fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_ylim(0, 105)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    fig.savefig(per_class_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return acc_plot_path, loss_plot_path, per_class_plot_path
