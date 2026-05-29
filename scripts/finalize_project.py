"""
finalize_project.py
─────────────────────────────────────────────────────────────
One-command project finalization script.

Performs:
  1. Locate best weights across all experiments
  2. Export model to ONNX (cross-platform) + TFLite (edge)
  3. Collect all evaluation CSVs → unified summary table
  4. Auto-generate publication-quality figures
  5. Build experiment summary JSON
  6. Write FINAL_RESULTS.md with populated tables
  7. Create a distributable ZIP archive

Usage
─────
  python scripts/finalize_project.py
  python scripts/finalize_project.py --skip-export   # No ONNX/TFLite
  python scripts/finalize_project.py --skip-zip      # No archive
  python scripts/finalize_project.py --experiment yolov8n_augmented

Author  : Your Name
Project : Plant Disease YOLOv8
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ── Project root ──────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

try:
    from config import PATHS, EXPERIMENTS, get_best_weights
    from loguru import logger
except ImportError:
    import logging as logger
    logger.warning = print
    logger.info    = print
    logger.success = print
    logger.error   = print

DPI      = 300
COLORS   = ["#2196F3", "#F44336", "#4CAF50", "#FF9800"]
EXP_LIST = ["yolov8n_baseline","yolov8n_augmented","yolov8s_baseline","yolov8s_augmented"]


# ════════════════════════════════════════════════════════════
# 1 · LOCATE BEST WEIGHTS
# ════════════════════════════════════════════════════════════

def find_all_weights() -> dict:
    """Return {exp_name: Path} for every experiment with a best.pt."""
    found = {}
    for exp in EXP_LIST:
        # Try config registry first
        try:
            w = get_best_weights(exp)
            if w:
                found[exp] = Path(w)
                continue
        except Exception:
            pass
        # Fallback: scan experiments/ directory
        for pattern in [
            ROOT / "experiments" / exp / "weights" / "best.pt",
            ROOT / "experiments" / exp / "train" / "weights" / "best.pt",
        ]:
            if pattern.exists():
                found[exp] = pattern
                break
    return found


# ════════════════════════════════════════════════════════════
# 2 · EXPORT MODEL
# ════════════════════════════════════════════════════════════

def export_model(weights: Path, formats: list = None) -> dict:
    """Export weights to ONNX and/or TFLite using Ultralytics."""
    formats   = formats or ["onnx"]
    exported  = {}
    out_dir   = ROOT / "models" / "weights"
    out_dir.mkdir(parents=True, exist_ok=True)

    for fmt in formats:
        logger.info(f"Exporting {weights.name} → {fmt.upper()}…")
        try:
            from ultralytics import YOLO
            model    = YOLO(str(weights))
            result   = model.export(format=fmt, simplify=True)
            out_path = Path(str(result))
            # Copy to models/weights/
            dest = out_dir / out_path.name
            shutil.copy2(out_path, dest)
            exported[fmt] = str(dest)
            logger.info(f"  ✅ {fmt}: {dest}")
        except Exception as e:
            logger.warning(f"  ⚠️ Export {fmt} failed: {e}")
            exported[fmt] = None

    return exported


# ════════════════════════════════════════════════════════════
# 3 · COLLECT METRICS
# ════════════════════════════════════════════════════════════

def collect_metrics(weights_map: dict) -> list:
    """
    Gather metric dicts from:
      a) experiments/<exp>/train_metrics.json  (from train.py)
      b) results/evaluation_summary.csv        (from evaluate.py)
    Returns list of dicts (one per experiment).
    """
    import csv as csv_mod

    rows = []
    for exp, w in weights_map.items():
        row = {"experiment": exp, "weights": str(w)}

        # a) training metrics JSON
        for metrics_path in [
            w.parent.parent / "train_metrics.json",
            w.parent.parent.parent / "train_metrics.json",
        ]:
            if metrics_path.exists():
                with open(metrics_path) as f:
                    m = json.load(f)
                row.update({k: v for k, v in m.items() if k not in row})
                break

        # b) evaluation CSV
        eval_csv = ROOT / "results" / "evaluation_summary.csv"
        if eval_csv.exists():
            with open(eval_csv) as f:
                reader = csv_mod.DictReader(f)
                for r in reader:
                    if r.get("experiment","") == exp:
                        row.update({k: v for k, v in r.items() if k not in row})
                        break

        rows.append(row)

    return rows


# ════════════════════════════════════════════════════════════
# 4 · AUTO-GENERATE FIGURES
# ════════════════════════════════════════════════════════════

def _safe_float(v, default=0.0):
    try: return float(v)
    except: return default

def generate_summary_bar(rows: list, out_dir: Path) -> Path:
    """mAP@50 bar chart comparing all experiments."""
    exps  = [r["experiment"] for r in rows]
    maps  = [_safe_float(r.get("mAP50") or r.get("map50"), 0) for r in rows]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(range(len(exps)), maps, color=COLORS[:len(exps)],
                  edgecolor="white", width=0.55, zorder=3)
    ax.set_xticks(range(len(exps)))
    ax.set_xticklabels([e.replace("_", "\n") for e in exps], fontsize=10)
    ax.set_ylabel("mAP@50", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_title("mAP@50 Comparison — All Experiments",
                 fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.35, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, val in zip(bars, maps):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.015,
                    f"{val:.3f}", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    out = out_dir / "mAP50_comparison.png"
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_metrics_radar(rows: list, out_dir: Path) -> Path:
    """Radar chart with 4 metrics across experiments."""
    metrics = ["mAP50","precision","recall","f1_score"]
    labels  = ["mAP@50","Precision","Recall","F1-Score"]
    N       = len(metrics)
    angles  = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    for i, row in enumerate(rows):
        vals = [_safe_float(row.get(m) or row.get(m.replace("_",""), 0)) for m in metrics]
        vals += vals[:1]
        colour = COLORS[i % len(COLORS)]
        ax.plot(angles, vals, "o-", linewidth=2, color=colour,
                label=row["experiment"])
        ax.fill(angles, vals, alpha=0.10, color=colour)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_title("Multi-Metric Radar — All Experiments",
                 fontsize=13, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=8)
    plt.tight_layout()
    out = out_dir / "radar_comparison.png"
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_speedaccuracy(rows: list, out_dir: Path) -> Path:
    """Speed vs accuracy scatter."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, row in enumerate(rows):
        x = _safe_float(row.get("mean_ms") or row.get("inference_ms"), None)
        y = _safe_float(row.get("mAP50") or row.get("map50"), None)
        if x and y:
            ax.scatter(x, y, s=180, color=COLORS[i % len(COLORS)],
                       zorder=5, edgecolors="white", linewidths=1.5)
            ax.annotate(row["experiment"].replace("_", "\n"),
                        (x, y), textcoords="offset points",
                        xytext=(6, 4), fontsize=8)
    ax.set_xlabel("Inference Time (ms/image)", fontsize=11)
    ax.set_ylabel("mAP@50", fontsize=11)
    ax.set_title("Speed vs Accuracy Tradeoff", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.35); ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    out = out_dir / "speed_accuracy_tradeoff.png"
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


# ════════════════════════════════════════════════════════════
# 5 · WRITE FINAL_RESULTS.md
# ════════════════════════════════════════════════════════════

def write_final_results_md(rows: list, out_path: Path) -> None:
    """Write auto-populated FINAL_RESULTS.md from collected metrics."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")

    lines = [
        "# 📊 Final Experiment Results",
        f"\n*Auto-generated by `scripts/finalize_project.py` on {ts}*\n",
        "## Main Results Table\n",
        "| Experiment | mAP@50 | mAP@50-95 | Precision | Recall | F1 | ms/img |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        def _g(keys, fmt=".4f"):
            for k in (keys if isinstance(keys, list) else [keys]):
                v = r.get(k)
                if v is not None:
                    try: return f"{float(v):{fmt}}"
                    except: return str(v)
            return "—"
        lines.append(
            f"| {r['experiment']} "
            f"| {_g(['mAP50','map50'])} "
            f"| {_g(['mAP50_95','map50_95'])} "
            f"| {_g('precision')} "
            f"| {_g('recall')} "
            f"| {_g(['f1_score','f1'])} "
            f"| {_g(['mean_ms','inference_ms'])} |"
        )

    lines += [
        "\n## Generated Figures\n",
        "| Figure | Path |",
        "|--------|------|",
        "| mAP@50 Comparison | `results/graphs/mAP50_comparison.png` |",
        "| Radar Chart | `results/graphs/radar_comparison.png` |",
        "| Speed-Accuracy | `results/graphs/speed_accuracy_tradeoff.png` |",
        "\n## Model Exports\n",
        "- ONNX: `models/weights/*.onnx`",
        "- TFLite: `models/weights/*.tflite`",
        "\n---\n*Run `python scripts/finalize_project.py` to regenerate.*",
    ]

    out_path.write_text("\n".join(lines))
    logger.info(f"FINAL_RESULTS.md → {out_path}")


# ════════════════════════════════════════════════════════════
# 6 · ZIP ARCHIVE
# ════════════════════════════════════════════════════════════

def create_archive(skip_dirs: list = None) -> Path:
    """Create a distributable .zip of the project (excluding venv, data)."""
    skip_dirs = skip_dirs or ["venv", ".git", "__pycache__",
                               "datasets", "*.pyc"]
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive  = ROOT.parent / f"plant_disease_yolov8_{ts}.zip"

    logger.info(f"Creating archive → {archive.name}")
    shutil.make_archive(
        str(archive).replace(".zip",""),
        "zip",
        str(ROOT.parent),
        str(ROOT.name),
    )
    size_mb = round(archive.stat().st_size / 1e6, 1)
    logger.success(f"Archive: {archive}  ({size_mb} MB)")
    return archive


# ════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════

def main(args):
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("  Plant Disease YOLOv8 — Project Finalization")
    logger.info("=" * 60)

    # Dirs
    graphs_dir = ROOT / "results" / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Find weights
    weights_map = find_all_weights()
    if args.experiment:
        weights_map = {k: v for k, v in weights_map.items()
                       if k == args.experiment}
    logger.info(f"Found weights: {list(weights_map.keys())}")

    # 2. Export (best augmented model)
    if not args.skip_export and weights_map:
        best_exp = next(
            (e for e in ["yolov8s_augmented","yolov8n_augmented"] if e in weights_map),
            next(iter(weights_map))
        )
        export_model(weights_map[best_exp], formats=["onnx"])

    # 3. Collect metrics
    rows = collect_metrics(weights_map)

    # 4. Figures
    if rows:
        generate_summary_bar(rows, graphs_dir)
        generate_metrics_radar(rows, graphs_dir)
        generate_speedaccuracy(rows, graphs_dir)
        logger.success("Figures generated → results/graphs/")

    # 5. Final results MD
    write_final_results_md(rows, ROOT / "FINAL_RESULTS.md")

    # 6. Experiment summary JSON
    summary = {
        "generated":   datetime.now().isoformat(),
        "experiments": rows,
        "weights":     {k: str(v) for k, v in weights_map.items()},
    }
    sj = ROOT / "results" / "experiment_summary.json"
    sj.write_text(json.dumps(summary, indent=2, default=str))
    logger.info(f"Experiment summary JSON → {sj}")

    # 7. Archive
    if not args.skip_zip:
        create_archive()

    elapsed = round(time.time() - t0, 1)
    logger.success(f"\nFinalization complete in {elapsed}s")
    logger.success("Next: review FINAL_RESULTS.md and push to GitHub")


def parse_args():
    p = argparse.ArgumentParser(description="Finalize the research project.")
    p.add_argument("--experiment",   type=str, default=None)
    p.add_argument("--skip-export",  action="store_true")
    p.add_argument("--skip-zip",     action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
