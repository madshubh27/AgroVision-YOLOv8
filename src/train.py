"""
YOLOv8 Training Pipeline
═════════════════════════════════════════════════════════════

Complete training workflow for plant disease detection using YOLOv8.

Features
────────
  • Transfer learning from pretrained YOLOv8 backbone (nano, small, medium)
  • Configurable hyperparameters from config.py
  • Automatic metrics tracking (JSON + CSV)
  • Named experiments with reproducible snapshots
  • Resume from checkpoints
  • Automatic model selection (yolov8n, yolov8s, etc.)
  • Multi-GPU support
  • Validation and evaluation during training
  • Google Colab compatible

Usage
─────
  # Single experiment
  python src/train.py --experiment yolov8n_baseline --epochs 100

  # With custom hyperparameters
  python src/train.py \\
      --experiment yolov8s_augmented \\
      --epochs 150 \\
      --batch 16 \\
      --lr0 0.001

  # Run all experiments sequentially
  python src/train.py --run-all

  # Resume from checkpoint
  python src/train.py --experiment yolov8n_baseline --resume

  # Show configuration and exit
  python src/train.py --config

Version : 3.0
Author  : Research Team
Project : Plant Disease Detection with YOLOv8
"""

import argparse
import csv
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Any

from ultralytics import YOLO
from loguru import logger

# Add src/ to Python path
sys.path.insert(0, str(Path(__file__).parent))
from config import (
    PATHS,
    TRAIN_CFG,
    EXPERIMENTS,
)


# ════════════════════════════════════════════════════════════
# CONFIGURATION & LOGGING SETUP
# ════════════════════════════════════════════════════════════

# Configure logger
logger.remove()  # Remove default handler
logger.add(
    sys.stderr,
    format="<level>[{level}]</level> | <cyan>{name}</cyan> - <level>{message}</level>",
    level="INFO",
)


# ════════════════════════════════════════════════════════════
# CORE TRAINING FUNCTION
# ════════════════════════════════════════════════════════════

def train_experiment(
    experiment_name: str,
    epochs: Optional[int] = None,
    batch: Optional[int] = None,
    lr0: Optional[float] = None,
    device: str = "",
    resume: bool = False,
    save_metrics: bool = True,
) -> Dict[str, Any]:
    """
    Train a YOLOv8 model for one experiment.

    Args:
        experiment_name : Key in EXPERIMENTS config
        epochs          : Override epoch count
        batch           : Override batch size
        lr0             : Override learning rate
        device          : Device ID ('0', 'cpu', 'mps') or '' for auto
        resume          : Resume from last checkpoint
        save_metrics    : Save training metrics to JSON/CSV

    Returns:
        Dictionary with training metrics
    """

    # ── Validate experiment ──────────────────────────────────
    if experiment_name not in EXPERIMENTS:
        logger.error(f"Unknown experiment: {experiment_name}")
        logger.info(f"Available experiments: {list(EXPERIMENTS.keys())}")
        raise ValueError(f"Experiment '{experiment_name}' not found")

    exp_config = EXPERIMENTS[experiment_name]
    model_name = exp_config["model"]
    data_yaml = exp_config["data_yaml"]
    description = exp_config.get("description", "")

    # ── Setup output directories ─────────────────────────────
    exp_dir = PATHS.experiments_dir / experiment_name
    weights_dir = exp_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    logger.info("╔" + "═" * 56 + "╗")
    logger.info(f"║  TRAINING SESSION: {experiment_name:<35}║")
    logger.info("╚" + "═" * 56 + "╝")
    logger.info(f"  Description  : {description}")
    logger.info(f"  Model        : {model_name}")
    logger.info(f"  Dataset      : {data_yaml}")
    logger.info(f"  Output dir   : {exp_dir}")

    # ── Resolve hyperparameters ──────────────────────────────
    n_epochs = epochs if epochs is not None else TRAIN_CFG.epochs
    n_batch = batch if batch is not None else TRAIN_CFG.batch
    n_lr0 = lr0 if lr0 is not None else TRAIN_CFG.lr0
    n_device = device if device else None

    logger.info(f"  Epochs       : {n_epochs}")
    logger.info(f"  Batch size   : {n_batch}")
    logger.info(f"  Learning rate: {n_lr0}")
    logger.info(f"  Device       : {n_device or 'auto'}")

    # ── Load or resume model ─────────────────────────────────
    if resume:
        last_ckpt = weights_dir / "last.pt"
        if last_ckpt.exists():
            logger.info(f"Resuming from checkpoint: {last_ckpt}")
            model = YOLO(str(last_ckpt))
        else:
            logger.warning("No checkpoint found, starting fresh")
            model = YOLO(f"{model_name}.pt")
    else:
        logger.info(f"Loading pretrained model: {model_name}")
        model = YOLO(f"{model_name}.pt")

    # ── Record start time ─────────────────────────────────────
    t_start = time.time()

    # ── Execute training ─────────────────────────────────────
    logger.info("Starting training...")
    try:
        results = model.train(
            # ── Dataset & Project Config ─────────────────────
            data=str(data_yaml),
            project=str(PATHS.experiments_dir),
            name=experiment_name,
            exist_ok=True,

            # ── Core Training Parameters ─────────────────────
            epochs=n_epochs,
            batch=n_batch,
            imgsz=TRAIN_CFG.imgsz,
            device=n_device,
            workers=TRAIN_CFG.workers,
            seed=TRAIN_CFG.seed,

            # ── Optimizer & Learning Rate ────────────────────
            optimizer=TRAIN_CFG.optimizer,
            lr0=n_lr0,
            lrf=TRAIN_CFG.lrf,
            momentum=TRAIN_CFG.momentum,
            weight_decay=TRAIN_CFG.weight_decay,
            cos_lr=TRAIN_CFG.cos_lr,

            # ── Warmup ───────────────────────────────────────
            warmup_epochs=TRAIN_CFG.warmup_epochs,
            warmup_momentum=TRAIN_CFG.warmup_momentum,

            # ── Regularization ───────────────────────────────
            dropout=TRAIN_CFG.dropout,
            label_smoothing=TRAIN_CFG.label_smoothing,

            # ── Augmentation ─────────────────────────────────
            mosaic=TRAIN_CFG.mosaic,
            mixup=TRAIN_CFG.mixup,
            degrees=TRAIN_CFG.degrees,
            translate=TRAIN_CFG.translate,
            scale=TRAIN_CFG.scale,
            flipud=TRAIN_CFG.flipud,
            fliplr=TRAIN_CFG.fliplr,
            hsv_h=TRAIN_CFG.hsv_h,
            hsv_s=TRAIN_CFG.hsv_s,
            hsv_v=TRAIN_CFG.hsv_v,

            # ── Validation & Checkpointing ───────────────────
            val=TRAIN_CFG.val,
            patience=TRAIN_CFG.patience,
            save_period=TRAIN_CFG.save_period,
            amp=TRAIN_CFG.amp,
            plots=TRAIN_CFG.plots,
            verbose=True,
            resume=resume,
        )

    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise

    # ── Calculate training time ──────────────────────────────
    t_elapsed = time.time() - t_start

    # ── Extract and save metrics ─────────────────────────────
    metrics = _extract_metrics(results, experiment_name, t_elapsed, model_name)

    if save_metrics:
        _save_metrics(metrics, exp_dir)

    # ── Copy best weights to central location ────────────────
    _save_best_weights(experiment_name, exp_dir)

    # ── Print summary ────────────────────────────────────────
    _print_training_summary(metrics)

    return metrics


# ════════════════════════════════════════════════════════════
# METRICS & RESULTS HANDLING
# ════════════════════════════════════════════════════════════

def _extract_metrics(
    results: Any,
    experiment_name: str,
    elapsed: float,
    model_name: str,
) -> Dict[str, Any]:
    """
    Extract training metrics from Ultralytics Results object.

    Returns:
        Dictionary with key training metrics
    """

    # Get results dictionary
    results_dict = getattr(results, "results_dict", {}) or {}

    # Helper to safely get metric values
    def _get(key: str, fallback=None) -> Any:
        for k in results_dict:
            if key.lower() in k.lower():
                try:
                    return round(float(results_dict[k]), 4)
                except (ValueError, TypeError):
                    return fallback
        return fallback

    return {
        "timestamp": datetime.now().isoformat(),
        "experiment": experiment_name,
        "model": model_name,
        "training_time_seconds": round(elapsed, 2),
        "training_time_minutes": round(elapsed / 60, 2),
        "mAP50": _get("mAP50", _get("mAP_0.5")),
        "mAP50_95": _get("mAP50-95", _get("mAP_0.5:0.95")),
        "precision": _get("precision"),
        "recall": _get("recall"),
        "fitness": _get("fitness"),
        "best_weights_path": str(
            PATHS.experiments_dir / experiment_name / "weights" / "best.pt"
        ),
    }


def _save_metrics(metrics: Dict[str, Any], exp_dir: Path) -> None:
    """Save metrics to JSON file."""
    json_path = exp_dir / "train_metrics.json"
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved: {json_path}")


def _save_best_weights(experiment_name: str, exp_dir: Path) -> None:
    """Copy best weights to central weights directory."""
    src = exp_dir / "weights" / "best.pt"
    if src.exists():
        PATHS.weights_dir.mkdir(parents=True, exist_ok=True)
        dest = PATHS.weights_dir / f"{experiment_name}_best.pt"
        shutil.copy2(src, dest)
        logger.info(f"Best weights copied: {dest}")


def _print_training_summary(metrics: Dict[str, Any]) -> None:
    """Print formatted training summary."""
    logger.success("╔" + "═" * 56 + "╗")
    logger.success("║  TRAINING COMPLETE" + " " * 37 + "║")
    logger.success("╚" + "═" * 56 + "╝")

    logger.info(f"  Experiment      : {metrics['experiment']}")
    logger.info(f"  Model           : {metrics['model']}")
    logger.info(f"  Training time   : {metrics['training_time_minutes']} min")
    logger.info("")
    logger.info(f"  mAP@50          : {metrics['mAP50']}")
    logger.info(f"  mAP@50-95       : {metrics['mAP50_95']}")
    logger.info(f"  Precision       : {metrics['precision']}")
    logger.info(f"  Recall          : {metrics['recall']}")
    logger.info("")
    logger.info(f"  Best weights    : {metrics['best_weights_path']}")


# ════════════════════════════════════════════════════════════
# BATCH TRAINING (RUN ALL)
# ════════════════════════════════════════════════════════════

def run_all_experiments(
    epochs: Optional[int] = None,
    batch: Optional[int] = None,
    lr0: Optional[float] = None,
    device: str = "",
) -> None:
    """
    Train all registered experiments sequentially.

    Saves comparison summary to results/all_experiments_summary.csv
    """

    logger.info("╔" + "═" * 56 + "╗")
    logger.info("║  BATCH TRAINING MODE - All Experiments" + " " * 17 + "║")
    logger.info("╚" + "═" * 56 + "╝")

    all_metrics = []
    exp_list = list(EXPERIMENTS.keys())

    for i, exp_name in enumerate(exp_list, 1):
        logger.info("")
        logger.info(f"[{i}/{len(exp_list)}] Starting: {exp_name}")
        logger.info("─" * 58)

        try:
            metrics = train_experiment(
                experiment_name=exp_name,
                epochs=epochs,
                batch=batch,
                lr0=lr0,
                device=device,
            )
            all_metrics.append(metrics)
            logger.success(f"✓ Completed: {exp_name}")

        except Exception as e:
            logger.error(f"✗ Failed: {exp_name} — {e}")
            all_metrics.append({"experiment": exp_name, "error": str(e)})

    # ── Save comparison CSV ──────────────────────────────────
    _save_comparison_csv(all_metrics)


def _save_comparison_csv(all_metrics: list) -> None:
    """Save all experiment metrics to comparison CSV."""
    if not all_metrics:
        logger.warning("No metrics to save")
        return

    csv_path = PATHS.results_dir / "all_experiments_summary.csv"
    PATHS.results_dir.mkdir(parents=True, exist_ok=True)

    keys = list(all_metrics[0].keys())

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_metrics)

    logger.success(f"Comparison CSV saved: {csv_path}")


# ════════════════════════════════════════════════════════════
# CLI ARGUMENT PARSER
# ════════════════════════════════════════════════════════════

def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="YOLOv8 Training Pipeline for Plant Disease Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/train.py --experiment yolov8n_baseline
  python src/train.py --experiment yolov8s_augmented --epochs 150 --batch 16
  python src/train.py --run-all --epochs 100
  python src/train.py --run-all --device 0
        """,
    )

    parser.add_argument(
        "--experiment",
        type=str,
        choices=list(EXPERIMENTS.keys()),
        help="Experiment name to run",
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Run all registered experiments sequentially",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override epoch count from config",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=None,
        help="Override batch size from config",
    )
    parser.add_argument(
        "--lr0",
        type=float,
        default=None,
        help="Override initial learning rate from config",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Device ID ('0', 'cpu', 'mps') or '' for auto",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from last checkpoint",
    )

    return parser.parse_args()


# ════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ════════════════════════════════════════════════════════════

def main() -> None:
    """Main entry point."""

    # Ensure output directories exist
    PATHS.experiments_dir.mkdir(parents=True, exist_ok=True)
    PATHS.weights_dir.mkdir(parents=True, exist_ok=True)
    PATHS.results_dir.mkdir(parents=True, exist_ok=True)

    # Parse arguments
    args = parse_arguments()

    # ── Batch training mode ──────────────────────────────────
    if args.run_all:
        run_all_experiments(
            epochs=args.epochs,
            batch=args.batch,
            lr0=args.lr0,
            device=args.device,
        )

    # ── Single experiment mode ───────────────────────────────
    elif args.experiment:
        train_experiment(
            experiment_name=args.experiment,
            epochs=args.epochs,
            batch=args.batch,
            lr0=args.lr0,
            device=args.device,
            resume=args.resume,
        )

    # ── No arguments provided ────────────────────────────────
    else:
        logger.info("╔" + "═" * 56 + "╗")
        logger.info("║  YOLOv8 Training Pipeline" + " " * 29 + "║")
        logger.info("╚" + "═" * 56 + "╝")
        logger.info("")
        logger.info("Usage:")
        logger.info("  Single experiment:")
        logger.info("    python src/train.py --experiment yolov8n_baseline")
        logger.info("")
        logger.info("  All experiments:")
        logger.info("    python src/train.py --run-all")
        logger.info("")
        logger.info("Available experiments:")
        for name in EXPERIMENTS.keys():
            logger.info(f"  • {name}")
        logger.info("")
        logger.info("For more options: python src/train.py --help")


if __name__ == "__main__":
    main()
