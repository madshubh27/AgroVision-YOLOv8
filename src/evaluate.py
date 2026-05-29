"""
evaluate.py
─────────────────────────────────────────────────────────────
Comprehensive evaluation pipeline for plant disease YOLOv8 models.

Metrics computed
────────────────
  • mAP@50              — standard object detection benchmark
  • mAP@50-95           — stricter multi-IoU metric
  • Precision           — TP / (TP + FP)
  • Recall              — TP / (TP + FN)
  • F1-Score            — harmonic mean of P and R
  • Inference time (ms) — average per image (with warmup)

Comparison utilities
────────────────────
  • Evaluate same model on clean vs. augmented test sets
  • Compare multiple experiments side-by-side
  • Export comparison table to CSV and Markdown

Usage
─────
  # Evaluate one experiment on its default test set
  python src/evaluate.py --experiment yolov8n_baseline

  # Compare all four experiments
  python src/evaluate.py --compare-all

  # Evaluate on a custom test folder
  python src/evaluate.py \
      --weights models/weights/yolov8n_baseline_best.pt \
      --data    configs/dataset.yaml \
      --split   test

  # Google Colab
  !python src/evaluate.py --experiment yolov8n_augmented

Author  : Your Name
Project : Plant Disease YOLOv8
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from loguru import logger
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from config import PATHS, EVAL_CFG, EXPERIMENTS, get_best_weights


# ════════════════════════════════════════════════════════════
# CORE EVALUATION
# ════════════════════════════════════════════════════════════

def evaluate_model(
    weights:    str,
    data_yaml:  str,
    split:      str   = "test",
    conf:       float = None,
    iou:        float = None,
    device:     str   = "",
    experiment_name: str = "eval",
) -> dict:
    """
    Run YOLOv8 validation and return a metrics dictionary.

    Args:
        weights         : Path to .pt weights file.
        data_yaml       : Path to dataset YAML.
        split           : Dataset split to evaluate on ('val' or 'test').
        conf            : Confidence threshold (default from EvalConfig).
        iou             : NMS IoU threshold.
        device          : Compute device.
        experiment_name : Used for output file naming.

    Returns:
        dict with mAP50, mAP50_95, precision, recall, f1, inference_ms.
    """
    weights_path = Path(weights)
    if not weights_path.exists():
        logger.error(f"Weights file not found: {weights_path}")
        sys.exit(1)

    conf_val = conf if conf is not None else EVAL_CFG.conf_threshold
    iou_val  = iou  if iou  is not None else EVAL_CFG.iou_threshold
    dev      = device or None

    logger.info("=" * 58)
    logger.info(f"  Evaluating  : {weights_path.name}")
    logger.info(f"  Split       : {split}")
    logger.info(f"  Conf / IoU  : {conf_val} / {iou_val}")
    logger.info("=" * 58)

    model = YOLO(str(weights_path))

    # ── Run validation ────────────────────────────────────────
    val_results = model.val(
        data    = data_yaml,
        split   = split,
        conf    = conf_val,
        iou     = iou_val,
        device  = dev,
        verbose = True,
        plots   = True,
        save_json = True,
        project = str(PATHS.results_dir / "eval_runs"),
        name    = experiment_name,
        exist_ok= True,
    )

    # ── Extract core metrics ──────────────────────────────────
    rd  = getattr(val_results, "results_dict", {}) or {}
    box = getattr(val_results, "box", None)

    def _g(key, fb=None):
        for k in rd:
            if key.lower() in k.lower():
                return round(float(rd[k]), 4)
        return fb

    precision = _g("precision")
    recall    = _g("recall")
    map50     = _g("mAP50",    _g("mAP_0.5"))
    map5095   = _g("mAP50-95", _g("mAP_0.5:0.95"))

    # F1 score
    f1 = None
    if precision is not None and recall is not None:
        denom = precision + recall
        f1 = round(2 * precision * recall / denom, 4) if denom > 0 else 0.0

    # ── Measure inference speed ───────────────────────────────
    inf_ms = _measure_inference_time(model, data_yaml, split, conf_val, iou_val, dev)

    metrics = {
        "experiment":     experiment_name,
        "weights":        str(weights_path),
        "split":          split,
        "mAP50":          map50,
        "mAP50_95":       map5095,
        "precision":      precision,
        "recall":         recall,
        "f1_score":       f1,
        "inference_ms":   inf_ms,
        "conf_threshold": conf_val,
        "iou_threshold":  iou_val,
    }

    _print_eval_metrics(metrics)

    # ── Save metrics JSON ─────────────────────────────────────
    out_dir = PATHS.results_dir / "eval_runs" / experiment_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


# ════════════════════════════════════════════════════════════
# INFERENCE TIME MEASUREMENT
# ════════════════════════════════════════════════════════════

def _measure_inference_time(
    model,
    data_yaml: str,
    split:     str,
    conf:      float,
    iou:       float,
    device,
    n_warmup:  int = None,
    n_runs:    int = None,
) -> Optional[float]:
    """
    Measure average per-image inference time with warmup.

    Warmup runs are discarded to avoid cold-start bias from
    CUDA kernel compilation and data-loader caching.

    Args:
        n_warmup : Number of discarded warmup runs.
        n_runs   : Number of timed runs.

    Returns:
        Mean inference time in milliseconds (per image), or None.
    """
    import yaml, cv2
    from pathlib import Path as P

    n_warmup = n_warmup or EVAL_CFG.n_timing_warmup
    n_runs   = n_runs   or EVAL_CFG.n_timing_measure

    # Find test images
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)
    base     = P(cfg.get("path", "."))
    img_dir  = base / cfg.get(split, split) if split in cfg else base / split / "images"
    if not img_dir.exists():
        logger.warning(f"Cannot find images for timing: {img_dir}")
        return None

    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
    all_imgs   = [f for f in img_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS]
    if not all_imgs:
        return None

    # Pick up to n_warmup + n_runs images (cycle if fewer)
    import itertools
    img_cycle = itertools.cycle(all_imgs)
    sample    = [next(img_cycle) for _ in range(n_warmup + n_runs)]

    # ── Warmup ────────────────────────────────────────────────
    logger.info(f"Timing: {n_warmup} warmup + {n_runs} measured runs …")
    for p in sample[:n_warmup]:
        model.predict(str(p), conf=conf, iou=iou, device=device, verbose=False)

    # ── Timed runs ────────────────────────────────────────────
    times = []
    for p in sample[n_warmup:]:
        t0 = time.perf_counter()
        model.predict(str(p), conf=conf, iou=iou, device=device, verbose=False)
        times.append((time.perf_counter() - t0) * 1000)  # ms

    mean_ms = round(float(np.mean(times)), 2)
    std_ms  = round(float(np.std(times)),  2)
    logger.info(f"Inference: {mean_ms} ± {std_ms} ms / image")
    return mean_ms


# ════════════════════════════════════════════════════════════
# COMPARISON UTILITIES
# ════════════════════════════════════════════════════════════

def compare_clean_vs_augmented(
    base_experiment:  str,
    aug_experiment:   str,
    split:            str = "test",
    device:           str = "",
) -> dict:
    """
    Evaluate a baseline and augmented experiment and print a comparison.

    This is the core research comparison:
      baseline model (trained on clean data) vs.
      augmented model (trained on augmented data)
    evaluated on the same held-out test set.

    Args:
        base_experiment : e.g. 'yolov8n_baseline'
        aug_experiment  : e.g. 'yolov8n_augmented'
        split           : Which split to evaluate on.

    Returns:
        Dict with 'baseline', 'augmented', and 'delta' sub-dicts.
    """
    # Locate weights
    base_w = get_best_weights(base_experiment)
    aug_w  = get_best_weights(aug_experiment)

    if base_w is None:
        logger.error(f"No weights found for '{base_experiment}'.")
        sys.exit(1)
    if aug_w is None:
        logger.error(f"No weights found for '{aug_experiment}'.")
        sys.exit(1)

    data_yaml = EXPERIMENTS[base_experiment]["data_yaml"]

    logger.info(f"\nComparing: {base_experiment}  vs.  {aug_experiment}\n")

    base_m = evaluate_model(str(base_w), data_yaml, split=split,
                             device=device, experiment_name=base_experiment)
    aug_m  = evaluate_model(str(aug_w),  data_yaml, split=split,
                             device=device, experiment_name=aug_experiment)

    # ── Compute deltas ────────────────────────────────────────
    metric_keys = ["mAP50", "mAP50_95", "precision", "recall", "f1_score"]
    delta = {}
    for k in metric_keys:
        b_val = base_m.get(k) or 0
        a_val = aug_m.get(k)  or 0
        delta[k] = round(a_val - b_val, 4)

    comparison = {
        "baseline":  base_m,
        "augmented": aug_m,
        "delta":     delta,
    }

    _print_comparison_table(base_m, aug_m, delta)
    _save_comparison(comparison, f"{base_experiment}_vs_{aug_experiment}")

    return comparison


def compare_all_experiments(split: str = "test", device: str = "") -> List[dict]:
    """
    Evaluate every registered experiment and build a summary table.
    """
    all_results = []
    for exp_name, exp_cfg in EXPERIMENTS.items():
        w = get_best_weights(exp_name)
        if w is None:
            logger.warning(f"Skipping '{exp_name}' — no weights found.")
            all_results.append({"experiment": exp_name, "status": "no_weights"})
            continue
        m = evaluate_model(str(w), exp_cfg["data_yaml"],
                           split=split, device=device,
                           experiment_name=exp_name)
        all_results.append(m)

    _save_all_results_csv(all_results)
    _print_leaderboard(all_results)
    return all_results


# ════════════════════════════════════════════════════════════
# REPORTING HELPERS
# ════════════════════════════════════════════════════════════

def _print_eval_metrics(m: dict) -> None:
    logger.success("─── Evaluation Results ────────────────────────")
    logger.info(f"  mAP@50      : {m['mAP50']}")
    logger.info(f"  mAP@50-95   : {m['mAP50_95']}")
    logger.info(f"  Precision   : {m['precision']}")
    logger.info(f"  Recall      : {m['recall']}")
    logger.info(f"  F1-Score    : {m['f1_score']}")
    logger.info(f"  Infer. time : {m['inference_ms']} ms/img")
    logger.info("─────────────────────────────────────────────────")


def _print_comparison_table(base: dict, aug: dict, delta: dict) -> None:
    w = 14
    header = f"{'Metric':<16} {'Baseline':>{w}} {'Augmented':>{w}} {'Δ (aug-base)':>{w}}"
    line   = "─" * len(header)
    print(f"\n{line}\n{header}\n{line}")
    for k in ["mAP50", "mAP50_95", "precision", "recall", "f1_score"]:
        sign = "+" if (delta.get(k) or 0) >= 0 else ""
        print(
            f"  {k:<14} "
            f"{str(base.get(k) or '-'):>{w}} "
            f"{str(aug.get(k)  or '-'):>{w}} "
            f"{sign}{delta.get(k) or 0:>{w-1}}"
        )
    infer_delta = (aug.get("inference_ms") or 0) - (base.get("inference_ms") or 0)
    sign = "+" if infer_delta >= 0 else ""
    print(
        f"  {'inference_ms':<14} "
        f"{str(base.get('inference_ms') or '-'):>{w}} "
        f"{str(aug.get('inference_ms')  or '-'):>{w}} "
        f"{sign}{round(infer_delta,2):>{w-1}}"
    )
    print(f"{line}\n")


def _print_leaderboard(results: List[dict]) -> None:
    """Print a ranked table of all experiments by mAP@50."""
    valid = [r for r in results if r.get("mAP50") is not None]
    valid.sort(key=lambda r: r.get("mAP50", 0), reverse=True)

    print("\n╔══ Experiment Leaderboard (by mAP@50) ══════════════════╗")
    print(f"  {'Rank':<5} {'Experiment':<28} {'mAP50':>7} {'mAP50-95':>9} {'F1':>7} {'ms/img':>8}")
    print("  " + "─" * 62)
    for i, r in enumerate(valid, 1):
        print(
            f"  {i:<5} {r['experiment']:<28} "
            f"{str(r.get('mAP50')):>7} "
            f"{str(r.get('mAP50_95')):>9} "
            f"{str(r.get('f1_score')):>7} "
            f"{str(r.get('inference_ms')):>8}"
        )
    print("╚" + "═" * 65 + "╝\n")


def _save_comparison(data: dict, name: str) -> None:
    out = PATHS.comparison_dir / f"{name}.json"
    PATHS.comparison_dir.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(data, f, indent=2, default=str)
    logger.info(f"Comparison saved → {out}")


def _save_all_results_csv(results: List[dict]) -> None:
    out = PATHS.results_dir / "evaluation_summary.csv"
    PATHS.results_dir.mkdir(parents=True, exist_ok=True)
    if not results:
        return
    keys = ["experiment", "mAP50", "mAP50_95", "precision", "recall",
            "f1_score", "inference_ms", "split", "conf_threshold"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    logger.info(f"Evaluation summary CSV → {out}")


# ════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate YOLOv8 plant disease models with full metrics.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--experiment", type=str,
                   choices=list(EXPERIMENTS.keys()),
                   help="Evaluate a registered experiment")
    p.add_argument("--weights",    type=str,
                   help="Path to custom .pt weights (alternative to --experiment)")
    p.add_argument("--data",       type=str,
                   default=str(PATHS.data_yaml),
                   help="Path to dataset.yaml")
    p.add_argument("--split",      type=str, default="test",
                   choices=["train", "val", "test"],
                   help="Dataset split to evaluate on")
    p.add_argument("--compare",    type=str, nargs=2,
                   metavar=("BASELINE", "AUGMENTED"),
                   help="Compare two experiments: --compare exp_a exp_b")
    p.add_argument("--compare-all", action="store_true",
                   help="Evaluate and compare all registered experiments")
    p.add_argument("--device",     type=str, default="",
                   help="Device: '0', 'cpu', 'mps', or '' (auto)")
    p.add_argument("--conf",       type=float, default=None)
    p.add_argument("--iou",        type=float, default=None)
    return p.parse_args()


if __name__ == "__main__":
    PATHS.make_all()
    args = parse_args()

    if args.compare_all:
        compare_all_experiments(split=args.split, device=args.device)

    elif args.compare:
        compare_clean_vs_augmented(
            base_experiment = args.compare[0],
            aug_experiment  = args.compare[1],
            split           = args.split,
            device          = args.device,
        )

    elif args.experiment:
        w = get_best_weights(args.experiment)
        if w is None:
            logger.error(f"No weights found for '{args.experiment}'.")
            sys.exit(1)
        data = EXPERIMENTS[args.experiment]["data_yaml"]
        evaluate_model(str(w), data, split=args.split,
                       conf=args.conf, iou=args.iou,
                       device=args.device,
                       experiment_name=args.experiment)

    elif args.weights:
        evaluate_model(args.weights, args.data,
                       split=args.split, conf=args.conf, iou=args.iou,
                       device=args.device, experiment_name="custom_eval")

    else:
        print("Usage:\n"
              "  python src/evaluate.py --experiment yolov8n_baseline\n"
              "  python src/evaluate.py --compare yolov8n_baseline yolov8n_augmented\n"
              "  python src/evaluate.py --compare-all\n"
              "  python src/evaluate.py --weights path/to/best.pt --data configs/dataset.yaml")
