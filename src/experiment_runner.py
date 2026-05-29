"""
experiment_runner.py
─────────────────────────────────────────────────────────────
Automated experiment orchestration pipeline.

Runs the full research workflow in one command:
  Step 1 — Train all four experiments (or skip if trained)
  Step 2 — Evaluate all experiments (mAP, P, R, F1)
  Step 3 — Run robustness tests across 9 conditions
  Step 4 — Run speed benchmarks
  Step 5 — Generate all plots
  Step 6 — Write experiment log and summary report

Each step is independently skippable via flags.

Usage
─────
  # Full pipeline (train + eval + robustness + plots)
  python src/experiment_runner.py --full

  # Skip training (weights already exist)
  python src/experiment_runner.py --full --skip-train

  # Only robustness + plots
  python src/experiment_runner.py --robustness --plots

  # Single experiment full pipeline
  python src/experiment_runner.py \
      --experiment yolov8n_augmented \
      --eval --robustness --plots

  # Google Colab
  !python src/experiment_runner.py --skip-train --eval --robustness --plots

Author  : Your Name
Project : Plant Disease YOLOv8
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))
from config import PATHS, EXPERIMENTS, get_best_weights


# ════════════════════════════════════════════════════════════
# LOGGING SETUP
# ════════════════════════════════════════════════════════════

def setup_logging(run_id: str) -> Path:
    """Configure loguru to write to a timestamped log file."""
    log_dir  = Path(str(PATHS.root)) / "logs" / "experiment_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"run_{run_id}.log"
    logger.add(str(log_path), level="DEBUG", rotation="50 MB",
               format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {message}")
    logger.info(f"Log file: {log_path}")
    return log_path


# ════════════════════════════════════════════════════════════
# STEP RUNNERS
# ════════════════════════════════════════════════════════════

def step_train(experiments: list, epochs: int = None,
               batch: int = None, device: str = "") -> dict:
    """Step 1 — Train experiments."""
    from train import train_experiment
    results = {}
    for exp in experiments:
        logger.info(f"[TRAIN] Starting: {exp}")
        try:
            m = train_experiment(exp, epochs=epochs, batch=batch, device=device)
            results[exp] = {"status": "ok", "metrics": m}
        except Exception as e:
            logger.error(f"[TRAIN] Failed {exp}: {e}")
            results[exp] = {"status": "error", "error": str(e)}
    return results


def step_evaluate(experiments: list, device: str = "") -> dict:
    """Step 2 — Evaluate all experiments."""
    from evaluate import evaluate_model
    results = {}
    for exp in experiments:
        w = get_best_weights(exp)
        if w is None:
            logger.warning(f"[EVAL] No weights for '{exp}' — skipping.")
            results[exp] = {"status": "skipped"}
            continue
        data = EXPERIMENTS[exp]["data_yaml"]
        logger.info(f"[EVAL] {exp}")
        try:
            m = evaluate_model(str(w), data, split="test",
                               device=device, experiment_name=exp)
            results[exp] = {"status": "ok", "metrics": m}
        except Exception as e:
            logger.error(f"[EVAL] Failed {exp}: {e}")
            results[exp] = {"status": "error", "error": str(e)}
    return results


def step_robustness(experiments: list, severity: int = 2, device: str = "") -> dict:
    """Step 3 — Robustness tests."""
    from robustness_testing import run_robustness_test
    results = {}
    for exp in experiments:
        w = get_best_weights(exp)
        if w is None:
            logger.warning(f"[ROBUSTNESS] No weights for '{exp}' — skipping.")
            continue
        data = EXPERIMENTS[exp]["data_yaml"]
        logger.info(f"[ROBUSTNESS] {exp}")
        try:
            r = run_robustness_test(str(w), data, experiment_name=exp,
                                    severity=severity, device=device)
            results[exp] = r
        except Exception as e:
            logger.error(f"[ROBUSTNESS] Failed {exp}: {e}")
    return results


def step_benchmark(experiments: list, device: str = "") -> dict:
    """Step 4 — Speed benchmarks."""
    from benchmark import run_benchmark
    results = {}
    for exp in experiments:
        w = get_best_weights(exp)
        if w is None:
            continue
        data = EXPERIMENTS[exp]["data_yaml"]
        logger.info(f"[BENCHMARK] {exp}")
        try:
            r = run_benchmark(str(w), data, exp, device)
            results[exp] = r
        except Exception as e:
            logger.error(f"[BENCHMARK] Failed {exp}: {e}")
    return results


def step_plots(experiments: list) -> None:
    """Step 5 — Generate all plots."""
    from plot_results import (plot_training_curves, plot_confusion_matrix,
                              plot_comparison_bar, plot_accuracy_robustness_tradeoff)
    from visualize_results import (plot_robustness_heatmap,
                                   plot_augmentation_comparison_chart,
                                   plot_radar_chart)

    eval_csv = PATHS.results_dir / "evaluation_summary.csv"

    for exp in experiments:
        logger.info(f"[PLOTS] Curves for {exp}")
        try:
            plot_training_curves(exp)
            plot_confusion_matrix(exp)
        except Exception as e:
            logger.warning(f"[PLOTS] Curve error ({exp}): {e}")

    # Cross-experiment plots
    if eval_csv.exists():
        try:
            plot_comparison_bar(str(eval_csv))
            plot_accuracy_robustness_tradeoff(str(eval_csv))
        except Exception as e:
            logger.warning(f"[PLOTS] Comparison error: {e}")

    # Robustness heatmap
    rob_dir = PATHS.experiments_dir / "robustness"
    try:
        plot_robustness_heatmap(str(rob_dir), experiments)
    except Exception as e:
        logger.warning(f"[PLOTS] Robustness heatmap error: {e}")

    # Radar chart
    if eval_csv.exists():
        try:
            plot_radar_chart(str(eval_csv))
        except Exception as e:
            logger.warning(f"[PLOTS] Radar chart error: {e}")

    # Augmentation comparison
    try:
        plot_augmentation_comparison_chart(str(rob_dir))
    except Exception as e:
        logger.warning(f"[PLOTS] Augmentation chart error: {e}")


# ════════════════════════════════════════════════════════════
# SUMMARY REPORT
# ════════════════════════════════════════════════════════════

def write_summary_report(
    run_id:    str,
    log_path:  Path,
    step_times: dict,
    all_results: dict,
) -> Path:
    """
    Write a JSON + Markdown experiment summary report.
    """
    report_dir = Path(str(PATHS.root)) / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    # JSON
    summary = {
        "run_id":      run_id,
        "timestamp":   datetime.now().isoformat(),
        "step_times":  step_times,
        "experiments": list(EXPERIMENTS.keys()),
        "results":     {k: str(v)[:300] for k, v in all_results.items()},
        "log_file":    str(log_path),
    }
    json_path = report_dir / f"experiment_summary_{run_id}.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # Markdown
    md_path = report_dir / f"experiment_summary_{run_id}.md"
    _write_md_report(md_path, run_id, step_times, all_results)

    logger.success(f"Summary report → {md_path}")
    return md_path


def _write_md_report(path: Path, run_id: str, step_times: dict, results: dict) -> None:
    lines = [
        f"# Experiment Run Report — {run_id}",
        f"\n**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}  ",
        f"**Project:** Plant Disease YOLOv8  ",
        f"**Experiments:** {', '.join(EXPERIMENTS.keys())}\n",
        "## Step Execution Times\n",
        "| Step | Duration (s) |",
        "|------|-------------|",
    ]
    for step, t in step_times.items():
        lines.append(f"| {step} | {round(t, 1)} |")

    total = sum(step_times.values())
    lines += [
        f"\n**Total runtime:** {round(total/60, 1)} minutes\n",
        "## Outputs Generated\n",
        f"- Training metrics: `experiments/*/train_metrics.json`",
        f"- Evaluation summary: `results/evaluation_summary.csv`",
        f"- Robustness reports: `experiments/robustness/*/robustness_report.json`",
        f"- Benchmark results: `benchmarks/*.json`",
        f"- Plots: `plots/`",
        f"- This report: `reports/`",
        "\n## Next Steps\n",
        "1. Review `results/evaluation_summary.csv` for metric comparison",
        "2. Review `plots/robustness/robustness_heatmap.png` for condition analysis",
        "3. Fill in `docs/EXPERIMENT_RESULTS.md` with your numerical results",
        "4. Use `docs/ROBUSTNESS_ANALYSIS.md` to write your research findings",
    ]
    path.write_text("\n".join(lines))


# ════════════════════════════════════════════════════════════
# MAIN ORCHESTRATOR
# ════════════════════════════════════════════════════════════

def run_pipeline(
    experiments:    list,
    do_train:       bool = True,
    do_eval:        bool = True,
    do_robustness:  bool = True,
    do_benchmark:   bool = True,
    do_plots:       bool = True,
    epochs:         int  = None,
    batch:          int  = None,
    severity:       int  = 2,
    device:         str  = "",
) -> None:
    """
    Execute the full experiment pipeline with timing per step.
    """
    run_id     = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path   = setup_logging(run_id)
    step_times = {}
    all_results= {}

    PATHS.make_all()

    def _timed_step(name: str, fn, *args, **kwargs):
        logger.info(f"\n{'='*55}\n  STEP: {name}\n{'='*55}")
        t0 = time.time()
        result = fn(*args, **kwargs)
        elapsed = time.time() - t0
        step_times[name] = elapsed
        logger.info(f"  ✅ {name} done in {elapsed:.1f}s")
        return result

    if do_train:
        r = _timed_step("Train", step_train, experiments, epochs, batch, device)
        all_results["train"] = r

    if do_eval:
        r = _timed_step("Evaluate", step_evaluate, experiments, device)
        all_results["eval"] = r

    if do_robustness:
        r = _timed_step("Robustness", step_robustness, experiments, severity, device)
        all_results["robustness"] = r

    if do_benchmark:
        r = _timed_step("Benchmark", step_benchmark, experiments, device)
        all_results["benchmark"] = r

    if do_plots:
        _timed_step("Plots", step_plots, experiments)

    report_path = write_summary_report(run_id, log_path, step_times, all_results)

    total = sum(step_times.values())
    logger.success(f"\n{'═'*55}")
    logger.success(f"  Pipeline complete in {total/60:.1f} min")
    logger.success(f"  Report → {report_path}")
    logger.success(f"{'═'*55}")


# ════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Automated experiment orchestration for plant disease YOLOv8 research.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # ── Scope ─────────────────────────────────────────────────
    p.add_argument("--full",       action="store_true",
                   help="Run ALL steps for ALL experiments")
    p.add_argument("--experiment", type=str, choices=list(EXPERIMENTS.keys()),
                   help="Run pipeline for a single experiment")

    # ── Step toggles ──────────────────────────────────────────
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--eval",       action="store_true")
    p.add_argument("--robustness", action="store_true")
    p.add_argument("--benchmark",  action="store_true")
    p.add_argument("--plots",      action="store_true")

    # ── Hyperparams ───────────────────────────────────────────
    p.add_argument("--epochs",   type=int, default=None)
    p.add_argument("--batch",    type=int, default=None)
    p.add_argument("--severity", type=int, default=2, choices=[1, 2, 3])
    p.add_argument("--device",   type=str, default="")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    experiments = (
        [args.experiment] if args.experiment
        else list(EXPERIMENTS.keys())
    )

    # Determine which steps to run
    explicit_steps = any([args.eval, args.robustness, args.benchmark, args.plots])

    if args.full:
        do_train      = not args.skip_train
        do_eval       = True
        do_robustness = True
        do_benchmark  = True
        do_plots      = True
    elif explicit_steps:
        do_train      = not args.skip_train
        do_eval       = args.eval
        do_robustness = args.robustness
        do_benchmark  = args.benchmark
        do_plots      = args.plots
    else:
        # Default: skip train, run everything else
        do_train      = False
        do_eval       = True
        do_robustness = True
        do_benchmark  = False
        do_plots      = True

    run_pipeline(
        experiments   = experiments,
        do_train      = do_train,
        do_eval       = do_eval,
        do_robustness = do_robustness,
        do_benchmark  = do_benchmark,
        do_plots      = do_plots,
        epochs        = args.epochs,
        batch         = args.batch,
        severity      = args.severity,
        device        = args.device,
    )
