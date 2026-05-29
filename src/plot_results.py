"""
plot_results.py
─────────────────────────────────────────────────────────────
Visualization toolkit for YOLOv8 plant disease research.

Generates
─────────
  1. Loss curves       — box loss, cls loss, dfl loss over epochs
  2. mAP curves        — mAP@50 and mAP@50-95 over training
  3. Confusion matrix  — per-class TP/FP/FN breakdown
  4. Prediction grid   — sample images with bounding box overlays
  5. Comparison bar chart — multi-experiment metric comparison

All plots saved as publication-quality PNG (300 DPI).
Non-interactive Agg backend used → works on headless servers and Colab.

Usage
─────
  # Plot training curves for an experiment
  python src/plot_results.py --experiment yolov8n_baseline --curves

  # Plot confusion matrix
  python src/plot_results.py --experiment yolov8n_baseline --confusion

  # Compare multiple experiments in bar chart
  python src/plot_results.py --compare-bar results/evaluation_summary.csv

  # Run all visualizations
  python src/plot_results.py --experiment yolov8n_baseline --all

Author  : Your Name
Project : Plant Disease YOLOv8
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")        # Non-interactive — Colab/headless safe
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))
from config import PATHS, EXPERIMENTS


# ────────────────────────────────────────────────────────────
# STYLE CONSTANTS
# ────────────────────────────────────────────────────────────

COLOURS = {
    "train_loss":  "#E74C3C",
    "val_loss":    "#3498DB",
    "map50":       "#2ECC71",
    "map5095":     "#F39C12",
    "precision":   "#9B59B6",
    "recall":      "#1ABC9C",
    "baseline":    "#3498DB",
    "augmented":   "#E74C3C",
    "grid_bg":     "#F8F9FA",
}

DPI      = 300
FONT     = "DejaVu Sans"
plt.rcParams.update({
    "font.family":     FONT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": COLOURS["grid_bg"],
    "axes.facecolor":   COLOURS["grid_bg"],
    "grid.alpha":       0.4,
    "axes.grid":        True,
})


# ════════════════════════════════════════════════════════════
# 1. TRAINING CURVES
# ════════════════════════════════════════════════════════════

def plot_training_curves(experiment_name: str) -> Optional[Path]:
    """
    Plot loss and mAP curves from YOLOv8's results.csv.

    YOLOv8 automatically writes a results.csv in the experiment folder
    with one row per epoch. This function reads it and plots:
      Row 1: Box loss (train & val) + Cls loss (train & val) + DFL loss
      Row 2: mAP@50 + mAP@50-95 + Precision + Recall

    Args:
        experiment_name : Must match a folder under experiments/.

    Returns:
        Path to saved PNG, or None if CSV not found.
    """
    csv_path = PATHS.experiments_dir / experiment_name / "results.csv"
    if not csv_path.exists():
        logger.warning(f"results.csv not found: {csv_path}")
        return None

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]   # strip whitespace

    # Normalise common column name variants across Ultralytics versions
    col_map = {
        "train/box_loss":     "train_box_loss",
        "train/cls_loss":     "train_cls_loss",
        "train/dfl_loss":     "train_dfl_loss",
        "val/box_loss":       "val_box_loss",
        "val/cls_loss":       "val_cls_loss",
        "val/dfl_loss":       "val_dfl_loss",
        "metrics/mAP50(B)":   "mAP50",
        "metrics/mAP50-95(B)":"mAP5095",
        "metrics/precision(B)":"precision",
        "metrics/recall(B)":  "recall",
    }
    df.rename(columns={k: v for k, v in col_map.items() if k in df.columns},
              inplace=True)

    epochs = range(1, len(df) + 1)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"Training Curves — {experiment_name}",
                 fontsize=15, fontweight="bold", y=1.01)

    def _plot(ax, col_train, col_val, title, ylabel="Loss"):
        if col_train in df:
            ax.plot(epochs, df[col_train], color=COLOURS["train_loss"],
                    label="Train", linewidth=1.8)
        if col_val in df:
            ax.plot(epochs, df[col_val], color=COLOURS["val_loss"],
                    label="Val", linewidth=1.8, linestyle="--")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.legend()

    def _plot_metric(ax, col, title, colour):
        if col in df:
            ax.plot(epochs, df[col], color=colour, linewidth=2)
            best_idx = df[col].idxmax()
            ax.scatter(best_idx + 1, df[col].iloc[best_idx],
                       color=colour, s=80, zorder=5,
                       label=f"Best: {df[col].iloc[best_idx]:.4f}")
            ax.legend()
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Epoch")

    _plot(axes[0, 0], "train_box_loss", "val_box_loss", "Box Loss")
    _plot(axes[0, 1], "train_cls_loss", "val_cls_loss", "Class Loss")
    _plot(axes[0, 2], "train_dfl_loss", "val_dfl_loss", "DFL Loss")
    _plot_metric(axes[1, 0], "mAP50",    "mAP@50",    COLOURS["map50"])
    _plot_metric(axes[1, 1], "mAP5095",  "mAP@50-95", COLOURS["map5095"])

    # Precision + Recall on same axis
    ax = axes[1, 2]
    if "precision" in df:
        ax.plot(epochs, df["precision"], color=COLOURS["precision"],
                label="Precision", linewidth=1.8)
    if "recall" in df:
        ax.plot(epochs, df["recall"], color=COLOURS["recall"],
                label="Recall", linewidth=1.8, linestyle="--")
    ax.set_title("Precision & Recall", fontweight="bold")
    ax.set_xlabel("Epoch"); ax.legend()

    plt.tight_layout()

    out = PATHS.graphs_dir / f"{experiment_name}_training_curves.png"
    PATHS.graphs_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.success(f"Training curves saved → {out}")
    return out


# ════════════════════════════════════════════════════════════
# 2. CONFUSION MATRIX
# ════════════════════════════════════════════════════════════

def plot_confusion_matrix(
    experiment_name: str,
    class_names:     Optional[List[str]] = None,
) -> Optional[Path]:
    """
    Load and re-plot the confusion matrix generated by Ultralytics.

    Ultralytics saves a confusion_matrix.png in the experiment folder.
    This function additionally saves a normalised version and prints
    per-class precision/recall extracted from the matrix.

    If the confusion_matrix_normalized.csv is available, it is
    preferred for a clean matplotlib re-render.
    """
    exp_dir = PATHS.experiments_dir / experiment_name

    # Check for Ultralytics-generated CSV (v8.0.196+)
    cm_csv = exp_dir / "confusion_matrix_normalized.csv"
    cm_png = exp_dir / "confusion_matrix.png"

    if cm_csv.exists():
        df = pd.read_csv(cm_csv, index_col=0)
        cm = df.values
        labels = list(df.columns)
        _render_confusion_matrix(cm, labels, experiment_name, normalised=True)

    elif cm_png.exists():
        # Just copy the existing PNG to our results folder
        import shutil
        out = PATHS.confusion_dir / f"{experiment_name}_confusion_matrix.png"
        PATHS.confusion_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cm_png, out)
        logger.info(f"Confusion matrix copied → {out}")
        return out

    else:
        logger.warning(
            f"No confusion matrix found for '{experiment_name}'.\n"
            "Run training/evaluation first with plots=True."
        )
        return None


def _render_confusion_matrix(
    cm: np.ndarray,
    labels: List[str],
    experiment_name: str,
    normalised: bool = True,
) -> Path:
    """Render and save a styled confusion matrix heatmap."""
    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(8, n), max(6, n - 1)))
    fig.patch.set_facecolor("white")

    im = ax.imshow(cm, cmap="Blues", aspect="auto",
                   vmin=0, vmax=1 if normalised else None)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted", fontweight="bold")
    ax.set_ylabel("True",      fontweight="bold")
    title_suffix = " (Normalised)" if normalised else ""
    ax.set_title(f"Confusion Matrix{title_suffix}\n{experiment_name}",
                 fontweight="bold", fontsize=12)

    # Annotate cells
    thresh = cm.max() / 2.0
    for i in range(n):
        for j in range(n):
            val = cm[i, j]
            ax.text(j, i, f"{val:.2f}" if normalised else str(int(val)),
                    ha="center", va="center",
                    color="white" if val > thresh else "black",
                    fontsize=8)

    plt.tight_layout()
    out = PATHS.confusion_dir / f"{experiment_name}_confusion_matrix.png"
    PATHS.confusion_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out), dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.success(f"Confusion matrix → {out}")
    return out


# ════════════════════════════════════════════════════════════
# 3. COMPARISON BAR CHART
# ════════════════════════════════════════════════════════════

def plot_comparison_bar(
    csv_path: str,
    metrics:  List[str] = None,
) -> Optional[Path]:
    """
    Generate a grouped bar chart comparing experiments across metrics.

    Reads results/evaluation_summary.csv produced by evaluate.py.

    Args:
        csv_path : Path to evaluation_summary.csv.
        metrics  : Metrics to plot (default: mAP50, mAP50_95, precision, recall, f1_score).
    """
    p = Path(csv_path)
    if not p.exists():
        logger.error(f"CSV not found: {csv_path}")
        return None

    df = pd.read_csv(p)
    if "experiment" not in df.columns:
        logger.error("CSV must have an 'experiment' column.")
        return None

    if metrics is None:
        metrics = ["mAP50", "mAP50_95", "precision", "recall", "f1_score"]
    metrics = [m for m in metrics if m in df.columns]

    if not metrics:
        logger.error("No valid metric columns found in CSV.")
        return None

    experiments = df["experiment"].tolist()
    n_exp  = len(experiments)
    n_met  = len(metrics)
    x      = np.arange(n_met)
    width  = 0.7 / n_exp

    fig, ax = plt.subplots(figsize=(max(12, n_met * 2.5), 7))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    palette = plt.cm.Set2(np.linspace(0, 1, n_exp))

    for i, (exp, row) in enumerate(zip(experiments, df.itertuples())):
        vals   = [getattr(row, m, 0) or 0 for m in metrics]
        offset = (i - n_exp / 2 + 0.5) * width
        bars   = ax.bar(x + offset, vals, width=width * 0.9,
                        color=palette[i], label=exp, zorder=3)

        # Value labels on bars
        for bar, val in zip(bars, vals):
            if val and val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.008,
                        f"{val:.3f}", ha="center", va="bottom",
                        fontsize=7, rotation=90)

    ax.set_title("Model Comparison — Evaluation Metrics",
                 fontsize=14, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="y", alpha=0.4, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    out = PATHS.comparison_dir / "experiment_comparison_bar.png"
    PATHS.comparison_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out), dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.success(f"Comparison bar chart → {out}")
    return out


# ════════════════════════════════════════════════════════════
# 4. ACCURACY VS ROBUSTNESS TRADEOFF PLOT
# ════════════════════════════════════════════════════════════

def plot_accuracy_robustness_tradeoff(csv_path: str) -> Optional[Path]:
    """
    Scatter plot of inference speed vs mAP@50 across experiments.

    Visualises the classic speed-accuracy tradeoff:
      X axis: Inference time (ms/image) → lower is faster
      Y axis: mAP@50                    → higher is better
      Bubble: Proportional to mAP@50-95
    """
    p = Path(csv_path)
    if not p.exists():
        logger.warning(f"CSV not found: {csv_path}")
        return None

    df = pd.read_csv(p).dropna(subset=["mAP50", "inference_ms"])
    if df.empty:
        logger.warning("No valid data for tradeoff plot.")
        return None

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")

    palette = plt.cm.Set1(np.linspace(0, 0.8, len(df)))

    for i, row in df.iterrows():
        size = (row.get("mAP50_95") or 0.5) * 2000
        ax.scatter(row["inference_ms"], row["mAP50"],
                   s=max(200, size), color=palette[i],
                   alpha=0.85, zorder=5, label=row["experiment"],
                   edgecolors="white", linewidths=1.5)
        ax.annotate(
            row["experiment"],
            (row["inference_ms"], row["mAP50"]),
            textcoords="offset points", xytext=(8, 4), fontsize=8,
        )

    ax.set_xlabel("Inference Time (ms / image) →  Faster", fontsize=11)
    ax.set_ylabel("mAP@50 →  More Accurate", fontsize=11)
    ax.set_title("Accuracy vs. Speed Tradeoff", fontsize=13,
                 fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()

    out = PATHS.comparison_dir / "accuracy_speed_tradeoff.png"
    plt.savefig(str(out), dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.success(f"Tradeoff plot → {out}")
    return out


# ════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Generate training and evaluation visualizations.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--experiment",   type=str, help="Experiment name")
    p.add_argument("--curves",       action="store_true", help="Plot training curves")
    p.add_argument("--confusion",    action="store_true", help="Plot confusion matrix")
    p.add_argument("--compare-bar",  type=str, metavar="CSV",
                   help="Bar chart from evaluation_summary.csv")
    p.add_argument("--tradeoff",     type=str, metavar="CSV",
                   help="Accuracy-speed tradeoff scatter from CSV")
    p.add_argument("--all",          action="store_true",
                   help="Generate all plots for --experiment")
    return p.parse_args()


if __name__ == "__main__":
    PATHS.make_all()
    args = parse_args()

    if args.compare_bar:
        plot_comparison_bar(args.compare_bar)

    if args.tradeoff:
        plot_accuracy_robustness_tradeoff(args.tradeoff)

    if args.experiment:
        if args.curves or args.all:
            plot_training_curves(args.experiment)
        if args.confusion or args.all:
            plot_confusion_matrix(args.experiment)

    if not any([args.curves, args.confusion, args.compare_bar,
                args.tradeoff, args.all]):
        print("Usage:\n"
              "  python src/plot_results.py --experiment yolov8n_baseline --all\n"
              "  python src/plot_results.py --compare-bar results/evaluation_summary.csv\n"
              "  python src/plot_results.py --tradeoff results/evaluation_summary.csv")
