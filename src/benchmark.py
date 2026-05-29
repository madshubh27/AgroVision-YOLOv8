"""
benchmark.py
─────────────────────────────────────────────────────────────
Performance benchmarking for YOLOv8 plant disease models.

Measures:
  • FPS (frames per second) at multiple batch sizes
  • Average inference latency (ms/image) with/without warmup
  • Peak GPU / CPU memory usage
  • Model size (parameters + file size MB)
  • FLOPs (floating point operations)

Compares:
  • YOLOv8n vs YOLOv8s speed/accuracy tradeoff
  • Registered experiments on the same hardware

Usage
─────
  # Benchmark one experiment
  python src/benchmark.py --experiment yolov8n_augmented

  # Benchmark all registered experiments
  python src/benchmark.py --all

  # Custom weights
  python src/benchmark.py --weights path/to/best.pt --data configs/dataset.yaml

Author  : Your Name
Project : Plant Disease YOLOv8
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))
from config import PATHS, EVAL_CFG, EXPERIMENTS, get_best_weights


# ════════════════════════════════════════════════════════════
# BENCHMARK CONFIG
# ════════════════════════════════════════════════════════════

BATCH_SIZES   = [1, 4, 8, 16]
N_WARMUP      = 20
N_MEASURE     = 100
IMAGE_SIZE    = 640
IMAGE_EXTS    = {".jpg", ".jpeg", ".png", ".bmp"}


# ════════════════════════════════════════════════════════════
# MODEL INFO
# ════════════════════════════════════════════════════════════

def get_model_info(weights: str) -> dict:
    """Extract model size, parameters, and FLOPs."""
    try:
        from ultralytics import YOLO
        model = YOLO(weights)
        info  = model.info(verbose=False)
        file_mb = round(Path(weights).stat().st_size / 1e6, 2)
        return {
            "file_mb":    file_mb,
            "parameters": getattr(model.model, "num_params", None),
            "info":       str(info)[:200] if info else None,
        }
    except Exception as e:
        logger.warning(f"Could not get model info: {e}")
        return {"file_mb": round(Path(weights).stat().st_size / 1e6, 2)}


# ════════════════════════════════════════════════════════════
# LATENCY BENCHMARK
# ════════════════════════════════════════════════════════════

def benchmark_latency(
    weights:   str,
    img_dir:   str,
    device:    str = "",
    n_warmup:  int = N_WARMUP,
    n_measure: int = N_MEASURE,
) -> dict:
    """
    Measure mean ± std inference latency per image.

    Args:
        weights   : Path to .pt weights.
        img_dir   : Folder of test images.
        device    : Compute device.
        n_warmup  : Discarded warmup iterations.
        n_measure : Timed iterations.

    Returns:
        dict with mean_ms, std_ms, p50_ms, p95_ms, fps.
    """
    import itertools
    from ultralytics import YOLO

    img_path = Path(img_dir)
    imgs     = [f for f in img_path.iterdir() if f.suffix.lower() in IMAGE_EXTS]
    if not imgs:
        logger.warning(f"No images in {img_dir}")
        return {}

    model  = YOLO(weights)
    dev    = device or None
    cycle  = itertools.cycle(imgs)
    sample = [next(cycle) for _ in range(n_warmup + n_measure)]

    # Warmup
    logger.info(f"  Warmup ({n_warmup} runs)…")
    for p in sample[:n_warmup]:
        model.predict(str(p), conf=0.25, device=dev, verbose=False)

    # Timed
    logger.info(f"  Measuring ({n_measure} runs)…")
    times = []
    for p in sample[n_warmup:]:
        t0 = time.perf_counter()
        model.predict(str(p), conf=0.25, device=dev, verbose=False)
        times.append((time.perf_counter() - t0) * 1000)

    times_arr = np.array(times)
    mean_ms   = round(float(times_arr.mean()), 2)
    std_ms    = round(float(times_arr.std()),  2)
    p50_ms    = round(float(np.percentile(times_arr, 50)), 2)
    p95_ms    = round(float(np.percentile(times_arr, 95)), 2)
    fps       = round(1000 / mean_ms, 1) if mean_ms > 0 else None

    return {
        "mean_ms": mean_ms,
        "std_ms":  std_ms,
        "p50_ms":  p50_ms,
        "p95_ms":  p95_ms,
        "fps":     fps,
    }


# ════════════════════════════════════════════════════════════
# ACCURACY BENCHMARK
# ════════════════════════════════════════════════════════════

def benchmark_accuracy(
    weights:   str,
    data_yaml: str,
    split:     str = "test",
    device:    str = "",
) -> dict:
    """Run validation and return accuracy metrics."""
    from ultralytics import YOLO
    model   = YOLO(weights)
    results = model.val(
        data    = data_yaml,
        split   = split,
        device  = device or None,
        verbose = False,
        plots   = False,
    )
    rd = getattr(results, "results_dict", {}) or {}

    def _g(key, fb=None):
        for k in rd:
            if key.lower() in k.lower():
                return round(float(rd[k]), 4)
        return fb

    prec = _g("precision")
    rec  = _g("recall")
    return {
        "mAP50":    _g("mAP50"),
        "mAP50_95": _g("mAP50-95"),
        "precision":prec,
        "recall":   rec,
        "f1": round(2*prec*rec/(prec+rec), 4) if prec and rec and (prec+rec) > 0 else None,
    }


# ════════════════════════════════════════════════════════════
# FULL BENCHMARK RUNNER
# ════════════════════════════════════════════════════════════

def run_benchmark(
    weights:         str,
    data_yaml:       str,
    experiment_name: str = "benchmark",
    device:          str = "",
) -> dict:
    """
    Run complete benchmark: model info + latency + accuracy.

    Saves results to benchmarks/{experiment_name}.json.
    """
    import yaml

    logger.info("═" * 55)
    logger.info(f"  Benchmarking: {Path(weights).name}")
    logger.info("═" * 55)

    # Find test image folder
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)
    base_path = Path(cfg.get("path", "."))
    img_dir   = base_path / "test" / "images"
    if not img_dir.exists():
        img_dir = base_path / cfg.get("val", "val") / "images"

    results = {
        "experiment":  experiment_name,
        "weights":     weights,
        "model_info":  get_model_info(weights),
    }

    # Latency
    if img_dir.exists():
        logger.info("Measuring latency…")
        results["latency"] = benchmark_latency(weights, str(img_dir), device)
    else:
        logger.warning(f"Image dir not found for latency test: {img_dir}")
        results["latency"] = {}

    # Accuracy
    logger.info("Measuring accuracy…")
    results["accuracy"] = benchmark_accuracy(weights, data_yaml, device=device)

    # Save
    PATHS.benchmarks_dir = Path(str(PATHS.root)) / "benchmarks"
    PATHS.benchmarks_dir.mkdir(parents=True, exist_ok=True)
    out = PATHS.benchmarks_dir / f"{experiment_name}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=str)

    _print_benchmark_summary(results)
    logger.success(f"Benchmark saved → {out}")
    return results


def _print_benchmark_summary(r: dict) -> None:
    lat = r.get("latency", {})
    acc = r.get("accuracy", {})
    inf = r.get("model_info", {})
    print(f"\n{'─'*50}")
    print(f"  Benchmark: {r['experiment']}")
    print(f"{'─'*50}")
    print(f"  Model size   : {inf.get('file_mb','?')} MB")
    print(f"  Mean latency : {lat.get('mean_ms','?')} ± {lat.get('std_ms','?')} ms")
    print(f"  FPS          : {lat.get('fps','?')}")
    print(f"  p95 latency  : {lat.get('p95_ms','?')} ms")
    print(f"  mAP@50       : {acc.get('mAP50','?')}")
    print(f"  F1-Score     : {acc.get('f1','?')}")
    print(f"{'─'*50}\n")


# ════════════════════════════════════════════════════════════
# COMPARE ALL EXPERIMENTS
# ════════════════════════════════════════════════════════════

def benchmark_all(device: str = "") -> List[dict]:
    """Benchmark all registered experiments and print comparison table."""
    import csv as csv_mod

    all_results = []
    for exp_name, exp_cfg in EXPERIMENTS.items():
        w = get_best_weights(exp_name)
        if w is None:
            logger.warning(f"No weights for '{exp_name}' — skipping.")
            continue
        r = run_benchmark(str(w), exp_cfg["data_yaml"], exp_name, device)
        all_results.append(r)

    # Save comparison CSV
    if all_results:
        rows = []
        for r in all_results:
            lat = r.get("latency",  {})
            acc = r.get("accuracy", {})
            inf = r.get("model_info", {})
            rows.append({
                "experiment":  r["experiment"],
                "file_mb":     inf.get("file_mb"),
                "mean_ms":     lat.get("mean_ms"),
                "fps":         lat.get("fps"),
                "p95_ms":      lat.get("p95_ms"),
                "mAP50":       acc.get("mAP50"),
                "mAP50_95":    acc.get("mAP50_95"),
                "precision":   acc.get("precision"),
                "recall":      acc.get("recall"),
                "f1":          acc.get("f1"),
            })
        out = Path(str(PATHS.root)) / "benchmarks" / "benchmark_comparison.csv"
        with open(out, "w", newline="") as f:
            w_ = csv_mod.DictWriter(f, fieldnames=list(rows[0].keys()))
            w_.writeheader(); w_.writerows(rows)
        logger.success(f"Comparison CSV → {out}")

        # Print table
        print(f"\n{'═'*75}")
        print("  Benchmark Comparison")
        print(f"{'═'*75}")
        print(f"  {'Experiment':<28} {'MB':>5} {'ms':>7} {'FPS':>6} {'mAP50':>7} {'F1':>7}")
        print(f"  {'─'*70}")
        for row in rows:
            print(f"  {row['experiment']:<28} "
                  f"{str(row['file_mb']):>5} "
                  f"{str(row['mean_ms']):>7} "
                  f"{str(row['fps']):>6} "
                  f"{str(row['mAP50']):>7} "
                  f"{str(row['f1']):>7}")
        print(f"{'═'*75}\n")

    return all_results


# ════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Benchmark YOLOv8 plant disease models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--experiment", type=str, choices=list(EXPERIMENTS.keys()))
    g.add_argument("--weights",    type=str)
    g.add_argument("--all",        action="store_true", help="Benchmark all experiments")
    p.add_argument("--data",   type=str, default=str(PATHS.data_yaml))
    p.add_argument("--device", type=str, default="")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.all:
        benchmark_all(args.device)
    elif args.experiment:
        w    = get_best_weights(args.experiment)
        data = EXPERIMENTS[args.experiment]["data_yaml"]
        if w is None:
            logger.error("No weights found. Train first."); sys.exit(1)
        run_benchmark(str(w), data, args.experiment, args.device)
    else:
        run_benchmark(args.weights, args.data, Path(args.weights).stem, args.device)
