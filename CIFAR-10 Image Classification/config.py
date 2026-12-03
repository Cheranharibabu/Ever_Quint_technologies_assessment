"""Central configuration for the CIFAR-10 Image Classification project."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


# Project root directory
BASE_DIR = Path(__file__).resolve().parent

# Directory paths
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
PLOTS_DIR = OUTPUTS_DIR / "plots"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# CIFAR-10 constants
CIFAR10_CLASSES: Tuple[str, ...] = (
    "Airplane",
    "Automobile",
    "Bird",
    "Cat",
    "Deer",
    "Dog",
    "Frog",
    "Horse",
    "Ship",
    "Truck",
)
NUM_CLASSES = len(CIFAR10_CLASSES)
IMAGE_SIZE = (32, 32)
IN_CHANNELS = 3

# Standard CIFAR-10 channel-wise mean and standard deviation (computed over training split)
CIFAR10_MEAN: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: Tuple[float, float, float] = (0.2470, 0.2435, 0.2616)


@dataclass
class TrainingConfig:
    """Configuration parameters for dataset loading, training, and evaluation."""

    seed: int = 42
    val_split: float = 0.1  # 5,000 validation images, 45,000 training images
    batch_size: int = 128
    epochs: int = 12
    learning_rate: float = 1.5e-3
    weight_decay: float = 1e-4
    optimizer_name: str = "adamw"
    scheduler_name: str = "cosine"
    min_lr: float = 1e-5
    grad_clip_norm: float = 1.0
    num_workers: int = 0  # Safe default on Windows to prevent multiprocessing spawn overhead/issues
    pin_memory: bool = True
    dropout_rate: float = 0.3
    data_dir: Path = field(default_factory=lambda: DATA_DIR)
    checkpoints_dir: Path = field(default_factory=lambda: CHECKPOINTS_DIR)
    plots_dir: Path = field(default_factory=lambda: PLOTS_DIR)
    predictions_dir: Path = field(default_factory=lambda: PREDICTIONS_DIR)
    reports_dir: Path = field(default_factory=lambda: REPORTS_DIR)

    def ensure_directories(self) -> None:
        """Create all required data and output directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.checkpoints_dir,
            self.checkpoints_dir / "baseline",
            self.checkpoints_dir / "residual",
            self.plots_dir,
            self.predictions_dir,
            self.reports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
