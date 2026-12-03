"""High-level training entry point for Baseline and Residual CIFAR-10 models."""

from pathlib import Path
from typing import Any, Dict

from config import TrainingConfig
from models import build_model, count_parameters
from training.trainer import Trainer
from utils.dataset import create_dataloaders, extract_sample_batch, validate_dataset_pipeline
from utils.logger import get_logger
from utils.reproducibility import get_device, get_hardware_summary, set_seed
from utils.visualization import plot_sample_grid, plot_training_curves


def run_training(
    model_name: str,
    config: TrainingConfig,
    resume: bool = False,
) -> Dict[str, Any]:
    """Execute dataset setup, model creation, training, and curve plotting."""
    config.ensure_directories()
    normalized = model_name.strip().lower()
    log_file = Path(config.reports_dir) / f"{normalized}_train.log"
    logger = get_logger(f"train.{normalized}", log_file=log_file)

    set_seed(config.seed)
    device = get_device()
    hw = get_hardware_summary()
    logger.info("Starting training for '%s' on device=%s (PyTorch %s)", normalized, hw["device"], hw["torch_version"])

    loaders = create_dataloaders(
        data_dir=config.data_dir,
        batch_size=config.batch_size,
        val_split=config.val_split,
        seed=config.seed,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        download=True,
    )
    dataset_stats = validate_dataset_pipeline(loaders)
    logger.info(
        "Dataset ready | train=%d val=%d test=%d | batch=%s",
        dataset_stats["train_size"],
        dataset_stats["val_size"],
        dataset_stats["test_size"],
        dataset_stats["train_batch_shape"],
    )

    sample_grid_path = Path(config.plots_dir) / "cifar10_sample_grid.png"
    if not sample_grid_path.exists():
        sample_imgs, sample_lbls = extract_sample_batch(loaders.val_loader, num_samples=16)
        plot_sample_grid(sample_imgs, sample_lbls, sample_grid_path, title="CIFAR-10 Dataset Samples")
        logger.info("Saved sample grid to %s", sample_grid_path)

    model = build_model(normalized, dropout_rate=config.dropout_rate)
    param_info = count_parameters(model)
    logger.info(
        "Model '%s' | Total params: %s | Trainable params: %s",
        normalized,
        f"{param_info['total_params']:,}",
        f"{param_info['trainable_params']:,}",
    )

    trainer = Trainer(
        model=model,
        model_name=normalized,
        config=config,
        device=device,
        logger=logger,
    )
    result = trainer.fit(loaders.train_loader, loaders.val_loader, resume=resume)

    loss_plot, acc_plot = plot_training_curves(
        history=result["history"],
        model_label=f"{normalized.capitalize()} CNN",
        loss_plot_path=Path(config.plots_dir) / f"{normalized}_loss_curve.png",
        acc_plot_path=Path(config.plots_dir) / f"{normalized}_accuracy_curve.png",
    )
    logger.info("Saved training curves: %s, %s", loss_plot, acc_plot)

    result["param_info"] = param_info
    result["loss_plot"] = str(loss_plot)
    result["acc_plot"] = str(acc_plot)
    return result
