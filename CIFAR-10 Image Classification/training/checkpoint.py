"""Model checkpoint saving, loading, and path management utilities."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.optim as optim


def get_checkpoint_paths(checkpoints_dir: Path, model_name: str) -> Tuple[Path, Path, Path]:
    """Return (best_checkpoint_path, latest_checkpoint_path, history_json_path) for a model."""
    model_dir = Path(checkpoints_dir) / model_name.lower()
    model_dir.mkdir(parents=True, exist_ok=True)
    return (
        model_dir / f"{model_name.lower()}_best.pth",
        model_dir / f"{model_name.lower()}_latest.pth",
        model_dir / f"{model_name.lower()}_history.json",
    )


def save_checkpoint(
    filepath: Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: Optional[Any],
    epoch: int,
    best_val_acc: float,
    history: Dict[str, Any],
    model_name: str,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save model, optimizer, scheduler states, and training history to disk."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "model_name": model_name,
        "epoch": int(epoch),
        "best_val_acc": float(best_val_acc),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "history": history,
    }
    if extra_metadata:
        payload["metadata"] = extra_metadata

    torch.save(payload, filepath)
    return filepath


def load_checkpoint(
    filepath: Path,
    model: nn.Module,
    optimizer: Optional[optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Load a saved checkpoint into a model (and optionally optimizer and scheduler)."""
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {filepath}")

    map_loc = device if device is not None else torch.device("cpu")
    checkpoint = torch.load(filepath, map_location=map_loc, weights_only=False)

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    return checkpoint
