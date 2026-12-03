"""Evaluation metrics computation for multi-class classification."""

from typing import Dict, List, Sequence
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from config import CIFAR10_CLASSES


def compute_accuracy(logits_or_preds: np.ndarray, targets: np.ndarray) -> float:
    """Compute top-1 classification accuracy given logits/probabilities or predicted class indices."""
    if logits_or_preds.ndim == 2:
        preds = np.argmax(logits_or_preds, axis=1)
    else:
        preds = logits_or_preds
    return float(accuracy_score(targets, preds))


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str] = CIFAR10_CLASSES,
) -> Dict[str, object]:
    """Compute overall and per-class evaluation metrics.

    Returns:
        Dictionary containing accuracy, macro/weighted precision, recall, F1,
        per-class metrics, and confusion matrix as nested lists.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    labels = list(range(len(class_names)))

    overall_acc = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="weighted", zero_division=0
    )

    per_p, per_r, per_f1, per_support = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)

    per_class: Dict[str, Dict[str, float]] = {}
    for idx, cls_name in enumerate(class_names):
        total_cls = int(cm[idx].sum())
        cls_acc = float(cm[idx, idx] / total_cls) if total_cls > 0 else 0.0
        per_class[cls_name] = {
            "accuracy": cls_acc,
            "precision": float(per_p[idx]),
            "recall": float(per_r[idx]),
            "f1_score": float(per_f1[idx]),
            "support": int(per_support[idx]),
        }

    return {
        "accuracy": overall_acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }
