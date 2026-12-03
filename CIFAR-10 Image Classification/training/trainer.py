"""Reusable PyTorch training engine with LR scheduling, gradient clipping, and checkpointing."""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from config import TrainingConfig
from training.checkpoint import get_checkpoint_paths, load_checkpoint, save_checkpoint
from utils.logger import get_logger


def build_optimizer(model: nn.Module, config: TrainingConfig) -> optim.Optimizer:
    """Create optimizer based on config.

    AdamW is used as the default because decoupled weight decay prevents weights from
    growing excessively while adaptive per-parameter step sizes converge reliably on
    CIFAR-10 within 15-20 epochs without manual learning rate warmup.
    """
    opt_name = config.optimizer_name.strip().lower()
    if opt_name == "adamw":
        return optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    if opt_name == "sgd":
        return optim.SGD(
            model.parameters(),
            lr=config.learning_rate,
            momentum=0.9,
            weight_decay=config.weight_decay,
            nesterov=True,
        )
    raise ValueError(f"Unsupported optimizer '{config.optimizer_name}'. Choose 'adamw' or 'sgd'.")


def build_scheduler(
    optimizer: optim.Optimizer, config: TrainingConfig
) -> Optional[optim.lr_scheduler.LRScheduler]:
    """Create learning rate scheduler based on config."""
    sched_name = config.scheduler_name.strip().lower()
    if sched_name == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, config.epochs),
            eta_min=config.min_lr,
        )
    if sched_name == "step":
        return optim.lr_scheduler.StepLR(
            optimizer,
            step_size=max(1, config.epochs // 3),
            gamma=0.2,
        )
    if sched_name in ("none", ""):
        return None
    raise ValueError(f"Unsupported scheduler '{config.scheduler_name}'. Choose 'cosine', 'step', or 'none'.")


class Trainer:
    """Handles training, validation, metric tracking, and checkpoint persistence."""

    def __init__(
        self,
        model: nn.Module,
        model_name: str,
        config: TrainingConfig,
        device: torch.device,
        logger=None,
    ) -> None:
        self.model = model.to(device)
        self.model_name = model_name.lower()
        self.config = config
        self.device = device
        self.logger = logger or get_logger(f"trainer.{self.model_name}")

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = build_optimizer(self.model, config)
        self.scheduler = build_scheduler(self.optimizer, config)

        self.best_path, self.latest_path, self.history_path = get_checkpoint_paths(
            config.checkpoints_dir, self.model_name
        )

        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "lr": [],
            "epoch_time_sec": [],
        }
        self.best_val_acc: float = 0.0
        self.start_epoch: int = 1

    def train_one_epoch(self, loader: DataLoader) -> Tuple[float, float]:
        """Run one full training epoch and return (average_loss, accuracy)."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()

            if self.config.grad_clip_norm and self.config.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.config.grad_clip_norm)

            self.optimizer.step()

            batch_size = labels.size(0)
            running_loss += float(loss.item()) * batch_size
            preds = outputs.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += batch_size

        return running_loss / max(1, total), correct / max(1, total)

    @torch.no_grad()
    def validate_one_epoch(self, loader: DataLoader) -> Tuple[float, float]:
        """Evaluate model on validation/test DataLoader and return (average_loss, accuracy)."""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            batch_size = labels.size(0)
            running_loss += float(loss.item()) * batch_size
            preds = outputs.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += batch_size

        return running_loss / max(1, total), correct / max(1, total)

    def _resume_if_requested(self, resume: bool) -> None:
        """Load latest checkpoint if resume=True and checkpoint exists."""
        if not resume:
            return
        if not self.latest_path.exists():
            self.logger.warning("Resume requested, but no checkpoint found at %s. Starting fresh.", self.latest_path)
            return

        ckpt = load_checkpoint(
            self.latest_path,
            self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            device=self.device,
        )
        self.start_epoch = int(ckpt["epoch"]) + 1
        self.best_val_acc = float(ckpt.get("best_val_acc", 0.0))
        if "history" in ckpt:
            self.history = ckpt["history"]
        self.logger.info(
            "Resumed %s training from epoch %d (best val acc: %.2f%%)",
            self.model_name,
            ckpt["epoch"],
            self.best_val_acc * 100.0,
        )

    def _save_history_json(self, total_duration_sec: float) -> None:
        """Persist training history and summary metadata to JSON."""
        payload: Dict[str, Any] = {
            "model_name": self.model_name,
            "epochs_completed": len(self.history["train_loss"]),
            "best_val_acc": float(self.best_val_acc),
            "total_duration_sec": float(total_duration_sec),
            "optimizer": self.config.optimizer_name,
            "scheduler": self.config.scheduler_name,
            "batch_size": self.config.batch_size,
            "initial_lr": self.config.learning_rate,
            "history": self.history,
        }
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.history_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        resume: bool = False,
    ) -> Dict[str, Any]:
        """Train the model for config.epochs and save best & latest checkpoints."""
        self._resume_if_requested(resume)
        overall_start = time.perf_counter()

        if self.start_epoch > self.config.epochs:
            self.logger.info(
                "Model %s already completed %d/%d epochs.",
                self.model_name,
                self.start_epoch - 1,
                self.config.epochs,
            )
            return {
                "history": self.history,
                "best_val_acc": self.best_val_acc,
                "total_duration_sec": float(sum(self.history.get("epoch_time_sec", []))),
                "best_checkpoint": str(self.best_path),
                "latest_checkpoint": str(self.latest_path),
            }

        for epoch in range(self.start_epoch, self.config.epochs + 1):
            epoch_start = time.perf_counter()
            current_lr = float(self.optimizer.param_groups[0]["lr"])

            train_loss, train_acc = self.train_one_epoch(train_loader)
            val_loss, val_acc = self.validate_one_epoch(val_loader)

            if self.scheduler is not None:
                self.scheduler.step()

            epoch_duration = time.perf_counter() - epoch_start

            self.history["train_loss"].append(float(train_loss))
            self.history["train_acc"].append(float(train_acc))
            self.history["val_loss"].append(float(val_loss))
            self.history["val_acc"].append(float(val_acc))
            self.history["lr"].append(current_lr)
            self.history["epoch_time_sec"].append(float(epoch_duration))

            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = float(val_acc)
                save_checkpoint(
                    filepath=self.best_path,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=epoch,
                    best_val_acc=self.best_val_acc,
                    history=self.history,
                    model_name=self.model_name,
                )

            save_checkpoint(
                filepath=self.latest_path,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                epoch=epoch,
                best_val_acc=self.best_val_acc,
                history=self.history,
                model_name=self.model_name,
            )

            self.logger.info(
                "[%s] Epoch %02d/%02d | LR: %.6f | Train Loss: %.4f Acc: %.2f%% | Val Loss: %.4f Acc: %.2f%% | Time: %.1fs%s",
                self.model_name.upper(),
                epoch,
                self.config.epochs,
                current_lr,
                train_loss,
                train_acc * 100.0,
                val_loss,
                val_acc * 100.0,
                epoch_duration,
                " [BEST]" if is_best else "",
            )

        total_duration = sum(self.history["epoch_time_sec"])
        wall_duration = time.perf_counter() - overall_start
        self._save_history_json(total_duration)
        self.logger.info(
            "Finished training %s in %.1fs (wall %.1fs). Best Val Acc: %.2f%%",
            self.model_name,
            total_duration,
            wall_duration,
            self.best_val_acc * 100.0,
        )

        return {
            "history": self.history,
            "best_val_acc": self.best_val_acc,
            "total_duration_sec": float(total_duration),
            "best_checkpoint": str(self.best_path),
            "latest_checkpoint": str(self.latest_path),
            "history_path": str(self.history_path),
        }
