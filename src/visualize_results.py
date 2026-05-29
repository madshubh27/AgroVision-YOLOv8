"""
visualize_results.py
─────────────────────────────────────────────────────────────
Research-grade visualization toolkit for robustness analysis.

Generates:
  1. Robustness heatmap  — conditions × experiments × metrics
  2. Augmentation comparison chart — clean vs augmented bars
  3. Radar/Spider chart  — multi-metric experiment comparison
  4. Per-condition line chart — metric vs condition severity
  5. Prediction sample grids — annotated bounding box outputs

All outputs: 300 DPI PNG, non-interactive Agg backend (Colab safe).

Usage
─────
  # All plots from robustness reports
  python src/visualize_results.py --robustness-dir experiments/robustness

  # Radar chart from evaluation CSV
  python src/visualize_results.py --radar results/evaluation_summary.csv

  # Comparison chart
  python src/visualize_results.py --compare results/evaluation_summary.csv

  # All
  python src/visualize_results.py --all

Author  : Your Name
Project : Plant Disease YOLOv8
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))
from config import PATHS
from robustness_testing import CONDITIONS, CONDITION_LABELS

# ── Style ─────────────────────────────────────────────────────
DPI = 300
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.grid": True,
    "grid.alpha": 0.35,
})

_CMAP_EXP = ["#3498DB", "#E74C3C", "#2ECC71", "#F39C12",
             "#9B59B6", "#1ABC9C", "#E67E22", "#34495E"]


# ════════════════════════════════════════════════════════════
# 1. ROBUSTNESS HEATMAP
# ════════════════════════════════════════════════════════════

def plot_robustness_heatmap(
    robustness_dir: str,
    experiments:    List[str] = None,
    metric:         str = "mAP50",
) -> Optional[Path]:
    """
    Heatmap: rows = experiments, columns = conditions, values = metric.

    Visually shows which model is most robust across which conditions.
    Green = high performance, Red = low performance.
    """
    rob_path = Path(robustness_dir)
    records  = {}

    # Load robustness JSONs
    for json_file in sorted(rob_path.glob("*/robustness_report.json")):
        try:
            with open(json_file) as f:
                report = json.load(f)
            exp_name = report.get("experiment", json_file.parent.name)
            if experiments and exp_name not in experiments:
                continue
            cond_data = {
                m["condition"]: m.get(metric)
                for m in report.get("conditions", [])
            }
            records[exp_name] = cond_data
        except Exception as e:
            logger.warning(f"Cannot load {json_file}: {e}")

    if not records:
        logger.warning("No robustness reports found for heatmap.")
        return None

    exp_names  = list(records.keys())
    cond_names = CONDITIONS
    cond_labels= [CONDITION_LABELS[c] for c in cond_names]

    # Build matrix
    matrix = np.full((len(exp_names), len(cond_names)), np.nan)
    for i, exp in enumerate(exp_names):
        for j, cond in enumerate(cond_names):
            v = records[exp].get(cond)
            if v is not None:
                matrix[i, j] = float(v)

    fig, ax = plt.subplots(figsize=(max(12, len(cond_names) * 1.4),
                                    max(4, len(exp_names) * 1.2)))

    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, label=metric, fraction=0.03, pad=0.02)

    ax.set_xticks(range(len(cond_names)))
    ax.set_xticklabels(cond_labels, rotation=40, ha="right", fontsize=9)
    ax.set_yticks(range(len(exp_names)))
    ax.set_yticklabels(exp_names, fontsize=9)
    ax.set_title(f"Robustness Heatmap — {metric} per Condition",
                 fontsize=13, fontweight="bold", pad=12)

    # Annotate cells
    for i in range(len(exp_names)):
        for j in range(len(cond_names)):
            v = matrix[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                        fontsize=8,
                        color="black" if 0.25 < v < 0.75 else "white")

    plt.tight_layout()
    out = Path(str(PATHS.root)) / "plots" / "robustness" / "robustness_heatmap.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.success(f"Robustness heatmap → {out}")
    return out


# ════════════════════════════════════════════════════════════
# 2. AUGMENTATION COMPARISON CHART
# ════════════════════════════════════════════════════════════

def plot_augmentation_comparison_chart(robustness_dir: str) -> Optional[Path]:
    """
    Bar chart: clean vs augmented mAP@50 for each condition.

    Pairs baseline (blue) and augmented (red) bars per condition
    to visually show the per-condition benefit of augmentation.
    """
    rob_path = Path(robustness_dir)
    paired   = {}   # {exp_name: {condition: mAP50}}

    for json_file in sorted(rob_path.glob("*/robustness_report.json")):
        try:
            with open(json_file) as f:
                report = json.load(f)
            exp_name = report.get("experiment", json_file.parent.name)
            paired[exp_name] = {
                m["condition"]: m.get("mAP50")
                for m in report.get("conditions", [])
            }
        except Exception:
            pass

    if len(paired) < 2:
        logger.warning("Need ≥2 experiments for augmentation comparison chart.")
        return None

    exp_names = list(paired.keys())[:2]    # baseline, augmented
    cond_list = [c for c in CONDITIONS if c != "clean"]
    cond_labels = [CONDITION_LABELS[c] for c in cond_list]

    x     = np.arange(len(cond_list))
    width = 0.35
    colours = ["#3498DB", "#E74C3C"]

    fig, ax = plt.subplots(figsize=(14, 6))
    for idx, (exp, colour) in enumerate(zip(exp_names, colours)):
        vals = [paired[exp].get(c) or 0 for c in cond_list]
        offset = (idx - 0.5) * width
        bars = ax.bar(x + offset, vals, width=width * 0.9,
                      color=colour, alpha=0.88, label=exp, zorder=3)
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.008,
                        f"{val:.3f}", ha="center", va="bottom",
                        fontsize=7, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(cond_labels, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("mAP@50", fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_title("mAP@50 per Condition: Baseline vs Augmented",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.4, zorder=0)

    plt.tight_layout()
    out = Path(str(PATHS.root)) / "plots" / "comparisons" / "augmentation_comparison.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.success(f"Augmentation comparison → {out}")
    return out


# ════════════════════════════════════════════════════════════
# 3. RADAR / SPIDER CHART
# ════════════════════════════════════════════════════════════

def plot_radar_chart(eval_csv: str) -> Optional[Path]:
    """
    Radar (spider) chart comparing experiments across 5 metrics.

    Each axis = one metric. Each polygon = one experiment.
    Gives a holistic multi-metric view at a glance.
    """
    csv_path = Path(eval_csv)
    if not csv_path.exists():
        logger.warning(f"CSV not found: {csv_path}")
        return None

    df = pd.read_csv(csv_path)
    metrics  = ["mAP50", "mAP50_95", "precision", "recall", "f1_score"]
    metrics  = [m for m in metrics if m in df.columns]
    if not metrics:
        logger.warning("No metric columns found.")
        return None

    N         = len(metrics)
    angles    = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles   += angles[:1]                     # close polygon
    labels    = metrics + [metrics[0]]

    fig, ax = plt.subplots(figsize=(8, 8),
                           subplot_kw=dict(polar=True))
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    for i, row in df.iterrows():
        if "experiment" not in row:
            continue
        vals  = [row.get(m) or 0 for m in metrics]
        vals += vals[:1]
        colour = _CMAP_EXP[i % len(_CMAP_EXP)]
        ax.plot(angles, vals, "o-", linewidth=2, color=colour,
                label=row["experiment"])
        ax.fill(angles, vals, alpha=0.12, color=colour)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8)
    ax.set_title("Multi-Metric Comparison (Radar Chart)",
                 fontsize=13, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.15), fontsize=9)

    plt.tight_layout()
    out = Path(str(PATHS.root)) / "plots" / "comparisons" / "radar_chart.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.success(f"Radar chart → {out}")
    return out


# ════════════════════════════════════════════════════════════
# 4. PER-CONDITION LINE CHART (SEVERITY)
# ════════════════════════════════════════════════════════════

def plot_condition_severity_lines(
    robustness_reports: List[str],
    metric: str = "mAP50",
) -> Optional[Path]:
    """
    Line chart showing how mAP drops as severity increases (1→2→3).

    Requires robustness tests to have been run at all three severity levels.
    """
    # Group reports by experiment and severity
    data = {}   # {exp: {severity: {condition: metric_val}}}
    for rp in robustness_reports:
        with open(rp) as f:
            report = json.load(f)
        exp = report.get("experiment", "?")
        sev = report.get("severity", 2)
        if exp not in data:
            data[exp] = {}
        data[exp][sev] = {
            m["condition"]: m.get(metric)
            for m in report.get("conditions", [])
            if m.get(metric) is not None
        }

    if not data:
        return None

    conditions = [c for c in CONDITIONS if c != "clean"]
    severities = [1, 2, 3]

    fig, axes = plt.subplots(1, len(data),
                             figsize=(6 * len(data), 5), sharey=True)
    if len(data) == 1:
        axes = [axes]

    for ax, (exp, sev_data) in zip(axes, data.items()):
        for cond in conditions:
            ys = [sev_data.get(sev, {}).get(cond) for sev in severities]
            if any(y is not None for y in ys):
                ax.plot(severities, [y or 0 for y in ys],
                        marker="o", label=CONDITION_LABELS[cond], linewidth=1.5)
        ax.set_title(exp, fontsize=11, fontweight="bold")
        ax.set_xlabel("Severity"); ax.set_ylabel(metric)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["Mild", "Moderate", "Severe"])
        ax.legend(fontsize=7, loc="lower left")

    fig.suptitle(f"{metric} vs. Degradation Severity by Condition",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = Path(str(PATHS.root)) / "plots" / "robustness" / "severity_lines.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.success(f"Severity line chart → {out}")
    return out


# ════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Generate robustness visualizations for plant disease YOLOv8.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--all",             action="store_true",
                   help="Generate all available plots")
    p.add_argument("--robustness-dir",  type=str,
                   default=str(Path(str(PATHS.root)) / "experiments" / "robustness"),
                   help="Directory containing robustness sub-folders")
    p.add_argument("--radar",           type=str,
                   default=str(PATHS.results_dir / "evaluation_summary.csv"),
                   help="Path to evaluation_summary.csv for radar chart")
    p.add_argument("--compare",         type=str,
                   help="Path to CSV for augmentation comparison chart")
    p.add_argument("--heatmap",         action="store_true")
    p.add_argument("--radar-chart",     action="store_true")
    p.add_argument("--aug-compare",     action="store_true")
    p.add_argument("--metric",          type=str, default="mAP50")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    rob_dir = args.robustness_dir
    csv_path = args.radar

    if args.all or args.heatmap:
        plot_robustness_heatmap(rob_dir, metric=args.metric)

    if args.all or args.aug_compare:
        plot_augmentation_comparison_chart(rob_dir)

    if args.all or args.radar_chart:
        if Path(csv_path).exists():
            plot_radar_chart(csv_path)
        else:
            logger.warning(f"CSV not found: {csv_path}")

    if not any([args.all, args.heatmap, args.aug_compare, args.radar_chart]):
        print("Usage:\n"
              "  python src/visualize_results.py --all\n"
              "  python src/visualize_results.py --heatmap\n"
              "  python src/visualize_results.py --radar-chart\n"
              "  python src/visualize_results.py --aug-compare")
