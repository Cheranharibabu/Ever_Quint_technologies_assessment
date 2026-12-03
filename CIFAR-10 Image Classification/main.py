"""Central command-line entry point for CIFAR-10 training, evaluation, comparison, and inference."""

import argparse
import json
import sys
from pathlib import Path

from config import CIFAR10_CLASSES, TrainingConfig
from models import build_model, count_parameters
from training.evaluate import compare_models, evaluate_model, predict_image
from training.train import run_training
from utils.reproducibility import get_hardware_summary


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for all supported project workflows."""
    parser = argparse.ArgumentParser(
        description="CIFAR-10 Image Classification CLI (Baseline CNN & Custom Residual CNN)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["train", "evaluate", "compare", "predict", "info"],
        help="Execution mode: train, evaluate, compare, predict, or info.",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["baseline", "residual"],
        default=None,
        help="Model architecture to use (required for train, evaluate, predict).",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to input image file (required for --mode predict).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        choices=["best", "latest"],
        default="best",
        help="Checkpoint variant to load for evaluate/predict (default: best).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Initial learning rate.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument(
        "--optimizer",
        type=str,
        choices=["adamw", "sgd"],
        default=None,
        help="Optimizer choice (default: adamw).",
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        choices=["cosine", "step", "none"],
        default=None,
        help="Learning rate scheduler (default: cosine).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from latest checkpoint if available.",
    )
    return parser


def _build_config_from_args(args: argparse.Namespace) -> TrainingConfig:
    config = TrainingConfig()
    if args.epochs is not None:
        if args.epochs < 1:
            raise ValueError("--epochs must be >= 1")
        config.epochs = args.epochs
    if args.batch_size is not None:
        if args.batch_size < 1:
            raise ValueError("--batch-size must be >= 1")
        config.batch_size = args.batch_size
    if args.lr is not None:
        if args.lr <= 0:
            raise ValueError("--lr must be > 0")
        config.learning_rate = args.lr
    if args.seed is not None:
        config.seed = args.seed
    if args.optimizer is not None:
        config.optimizer_name = args.optimizer
    if args.scheduler is not None:
        config.scheduler_name = args.scheduler
    return config


def print_project_info(config: TrainingConfig) -> None:
    """Display hardware details, configuration, classes, and model parameter summaries."""
    hw = get_hardware_summary()
    baseline = build_model("baseline", dropout_rate=config.dropout_rate)
    residual = build_model("residual", dropout_rate=config.dropout_rate)

    info = {
        "hardware": hw,
        "cifar10_classes": list(CIFAR10_CLASSES),
        "default_training_config": {
            "seed": config.seed,
            "val_split": config.val_split,
            "batch_size": config.batch_size,
            "epochs": config.epochs,
            "learning_rate": config.learning_rate,
            "weight_decay": config.weight_decay,
            "optimizer": config.optimizer_name,
            "scheduler": config.scheduler_name,
            "num_workers": config.num_workers,
        },
        "models": {
            "baseline": count_parameters(baseline),
            "residual": count_parameters(residual),
        },
    }
    print(json.dumps(info, indent=2))


def main(argv=None) -> int:
    """Parse CLI arguments and dispatch the requested workflow."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = _build_config_from_args(args)

        if args.mode == "info":
            print_project_info(config)
            return 0

        if args.mode == "compare":
            result = compare_models(config)
            print(
                f"Comparison complete. Report saved to: {result['markdown_report']}\n"
                f"Baseline Test Acc: {result['baseline']['accuracy']*100:.2f}% | "
                f"Residual Test Acc: {result['residual']['accuracy']*100:.2f}%"
            )
            return 0

        if not args.model:
            parser.error(f"--model is required when --mode is '{args.mode}'.")

        if args.mode == "train":
            result = run_training(args.model, config, resume=args.resume)
            print(
                f"Training finished for '{args.model}'. Best Val Acc: {result['best_val_acc']*100:.2f}% | "
                f"Best checkpoint: {result['best_checkpoint']}"
            )
            return 0

        if args.mode == "evaluate":
            result = evaluate_model(args.model, config, checkpoint_type=args.checkpoint)
            print(
                f"Evaluation finished for '{args.model}'. Test Loss: {result['test_loss']:.4f} | "
                f"Test Acc: {result['accuracy']*100:.2f}% | Macro F1: {result['macro_f1']:.4f}"
            )
            return 0

        if args.mode == "predict":
            if not args.image:
                parser.error("--image is required when --mode is 'predict'.")
            result = predict_image(
                args.model,
                Path(args.image),
                config,
                checkpoint_type=args.checkpoint,
            )
            print(json.dumps(result, indent=2))
            return 0

    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
