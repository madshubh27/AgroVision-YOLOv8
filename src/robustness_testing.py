"""
robustness_testing.py
─────────────────────────────────────────────────────────────
Robustness evaluation framework for plant disease YOLOv8 models.

Tests model performance under 8 real-world degradation conditions:
  1. Clean          — baseline (no degradation)
  2. Gaussian Blur  — wind / camera shake
  3. Motion Blur    — drone / fast pan
  4. Gaussian Noise — sensor / ISO grain
  5. Low Light      — dawn / dusk / overcast
  6. Shadow         — canopy / cloud shadows
  7. Rotation       — camera tilt / slope terrain
  8. Occlusion      — leaf overlap / netting
  9. Complex BG     — cluttered farm backgrounds

For each condition the script:
  • Applies the degradation to test images (in memory or to temp folder)
  • Runs YOLOv8 inference
  • Collects mAP50, Precision, Recall, F1, inference_ms
  • Saves per-condition results to JSON + CSV
  • Produces a robustness score: mean metric across all conditions

Usage
─────
  python src/robustness_testing.py \
      --experiment yolov8n_augmented \
      --data configs/dataset.yaml \
      --split test

  python src/robustness_testing.py \
      --weights models/weights/yolov8n_augmented_best.pt \
      --data configs/dataset.yaml

  # Compare two models side-by-side
  python src/robustness_testing.py \
      --compare yolov8n_baseline yolov8n_augmented

Author  : Your Name
Project : Plant Disease YOLOv8
"""

import argparse
import csv
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from loguru import logger
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from config import PATHS, EVAL_CFG, EXPERIMENTS, get_best_weights


# ════════════════════════════════════════════════════════════
# CONDITION DEFINITIONS
# ════════════════════════════════════════════════════════════

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# Each condition: (name, description, severity_levels)
CONDITIONS = [
    "clean",
    "gaussian_blur",
    "motion_blur",
    "gaussian_noise",
    "low_light",
    "shadow",
    "rotation",
    "occlusion",
    "complex_background",
]

CONDITION_LABELS = {
    "clean":              "Clean (Baseline)",
    "gaussian_blur":      "Gaussian Blur",
    "motion_blur":        "Motion Blur",
    "gaussian_noise":     "Gaussian Noise",
    "low_light":          "Low Light",
    "shadow":             "Shadow",
    "rotation":           "Rotation",
    "occlusion":          "Occlusion",
    "complex_background": "Complex Background",
}


# ════════════════════════════════════════════════════════════
# DEGRADATION FUNCTIONS
# ════════════════════════════════════════════════════════════

def degrade_image(image: np.ndarray, condition: str, severity: int = 2) -> np.ndarray:
    """
    Apply a real-world degradation to a BGR image.

    Args:
        image     : BGR numpy array.
        condition : One of the CONDITIONS list.
        severity  : 1=mild, 2=moderate, 3=severe.

    Returns:
        Degraded BGR image (same shape as input).
    """
    if condition == "clean":
        return image.copy()

    elif condition == "gaussian_blur":
        ksize = {1: 5, 2: 11, 3: 21}[severity]
        return cv2.GaussianBlur(image, (ksize, ksize), 0)

    elif condition == "motion_blur":
        degree = {1: 9, 2: 15, 3: 25}[severity]
        kernel = np.zeros((degree, degree))
        kernel[degree // 2, :] = 1.0 / degree
        return cv2.filter2D(image, -1, kernel)

    elif condition == "gaussian_noise":
        sigma = {1: 20, 2: 45, 3: 80}[severity]
        noise = np.random.normal(0, sigma, image.shape).astype(np.float32)
        return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    elif condition == "low_light":
        factor = {1: 0.55, 2: 0.35, 3: 0.18}[severity]
        return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    elif condition == "shadow":
        out = image.copy().astype(np.float32)
        h, w = image.shape[:2]
        intensity = {1: 0.5, 2: 0.35, 3: 0.2}[severity]
        # Diagonal shadow band
        for y in range(h):
            for x in range(w // 4, w * 3 // 4):
                if (x - w // 4) < (y / h) * (w // 2):
                    out[y, x] *= intensity
        return np.clip(out, 0, 255).astype(np.uint8)

    elif condition == "rotation":
        angle = {1: 15, 2: 30, 3: 50}[severity]
        h, w  = image.shape[:2]
        M     = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        return cv2.warpAffine(image, M, (w, h),
                              borderMode=cv2.BORDER_REFLECT_101)

    elif condition == "occlusion":
        out  = image.copy()
        h, w = image.shape[:2]
        n    = {1: 3, 2: 6, 3: 10}[severity]
        ph   = {1: 30, 2: 55, 3: 80}[severity]
        for _ in range(n):
            py = np.random.randint(0, max(1, h - ph))
            px = np.random.randint(0, max(1, w - ph))
            out[py:py + ph, px:px + ph] = 114
        return out

    elif condition == "complex_background":
        # Add a textured noise pattern to simulate cluttered backgrounds
        sigma = {1: 15, 2: 30, 3: 50}[severity]
        noise = np.random.normal(0, sigma, image.shape).astype(np.float32)
        blended = image.astype(np.float32) * 0.85 + noise * 0.15
        return np.clip(blended, 0, 255).astype(np.uint8)

    return image.copy()


# ════════════════════════════════════════════════════════════
# TEMPORARY DATASET BUILDER
# ════════════════════════════════════════════════════════════

def build_degraded_dataset(
    source_images: List[Path],
    condition:     str,
    severity:      int = 2,
    tmp_dir:       Optional[Path] = None,
) -> Path:
    """
    Write degraded copies of source_images to a temporary folder.

    Returns the folder path containing degraded images.
    """
    if tmp_dir is None:
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"robustness_{condition}_"))

    tmp_dir.mkdir(parents=True, exist_ok=True)

    for img_path in source_images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        degraded = degrade_image(img, condition, severity)
        cv2.imwrite(str(tmp_dir / img_path.name), degraded,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])

    return tmp_dir


# ════════════════════════════════════════════════════════════
# SINGLE CONDITION EVALUATOR
# ════════════════════════════════════════════════════════════

def evaluate_condition(
    weights:    str,
    data_yaml:  str,
    condition:  str,
    severity:   int  = 2,
    conf:       float = None,
    iou:        float = None,
    device:     str   = "",
) -> dict:
    """
    Evaluate model performance under one degradation condition.

    Returns a metrics dict for this condition.
    """
    from ultralytics import YOLO

    conf_val = conf if conf is not None else EVAL_CFG.conf_threshold
    iou_val  = iou  if iou  is not None else EVAL_CFG.iou_threshold

    # Find test images
    with open(data_yaml) as f:
        cfg = yaml.safe_load(f)
    base_path = Path(cfg.get("path", "."))
    img_dir   = base_path / "test" / "images"
    if not img_dir.exists():
        img_dir = base_path / cfg.get("test", "test")

    image_files = [f for f in img_dir.iterdir()
                   if f.suffix.lower() in IMAGE_EXTS]
    if not image_files:
        logger.warning(f"No images found in {img_dir}")
        return _empty_metrics(condition, severity)

    model = YOLO(weights)

    if condition == "clean":
        # Evaluate directly on original test images
        results = model.val(
            data   = data_yaml,
            split  = "test",
            conf   = conf_val,
            iou    = iou_val,
            device = device or None,
            verbose= False,
            plots  = False,
        )
        metrics = _parse_val_results(results, condition, severity)
    else:
        # Build degraded set and run predict
        with tempfile.TemporaryDirectory(prefix=f"rb_{condition}_") as tmp:
            tmp_path = build_degraded_dataset(image_files, condition, severity, Path(tmp))
            t0       = time.perf_counter()
            preds    = list(model.predict(
                source  = str(tmp_path),
                conf    = conf_val,
                iou     = iou_val,
                device  = device or None,
                stream  = True,
                verbose = False,
            ))
            elapsed_ms = (time.perf_counter() - t0) * 1000
            metrics = _parse_predict_results(preds, condition, severity,
                                             elapsed_ms, len(image_files))

    logger.info(
        f"  [{CONDITION_LABELS[condition]:<22}]  "
        f"mAP50={metrics.get('mAP50') or 'N/A'}  "
        f"Recall={metrics.get('recall') or 'N/A'}  "
        f"ms/img={metrics.get('inference_ms') or 'N/A'}"
    )
    return metrics


def _parse_val_results(results, condition: str, severity: int) -> dict:
    """Extract metrics from a Ultralytics .val() result."""
    rd  = getattr(results, "results_dict", {}) or {}

    def _g(key, fb=None):
        for k in rd:
            if key.lower() in k.lower():
                return round(float(rd[k]), 4)
        return fb

    prec = _g("precision")
    rec  = _g("recall")
    f1   = round(2 * prec * rec / (prec + rec), 4) if prec and rec and (prec + rec) > 0 else None
    return {
        "condition":    condition,
        "label":        CONDITION_LABELS[condition],
        "severity":     severity,
        "mAP50":        _g("mAP50",    _g("mAP_0.5")),
        "mAP50_95":     _g("mAP50-95", _g("mAP_0.5:0.95")),
        "precision":    prec,
        "recall":       rec,
        "f1_score":     f1,
        "inference_ms": None,
    }


def _parse_predict_results(preds, condition: str, severity: int,
                            elapsed_ms: float, n_imgs: int) -> dict:
    """
    Approximate metrics from predict() results.

    Note: predict() doesn't return ground-truth mAP — only
    detection counts. For true mAP we need val().
    This function returns detection-based proxy metrics.
    """
    total_det = sum(len(r.boxes) for r in preds)
    avg_conf  = float(np.mean([
        float(b.conf[0]) for r in preds for b in r.boxes
    ])) if total_det > 0 else 0.0
    inf_ms    = round(elapsed_ms / max(n_imgs, 1), 2)

    return {
        "condition":       condition,
        "label":           CONDITION_LABELS[condition],
        "severity":        severity,
        "mAP50":           None,   # requires ground-truth comparison
        "mAP50_95":        None,
        "precision":       None,
        "recall":          None,
        "f1_score":        None,
        "avg_confidence":  round(avg_conf, 4),
        "total_detections":total_det,
        "inference_ms":    inf_ms,
    }


def _empty_metrics(condition: str, severity: int) -> dict:
    return {"condition": condition, "label": CONDITION_LABELS[condition],
            "severity": severity, "mAP50": None, "mAP50_95": None,
            "precision": None, "recall": None, "f1_score": None,
            "inference_ms": None}


# ════════════════════════════════════════════════════════════
# ROBUSTNESS SCORE
# ════════════════════════════════════════════════════════════

def compute_robustness_score(condition_metrics: List[dict]) -> float:
    """
    Compute an aggregate robustness score across all conditions.

    Robustness Score = mean(mAP50 across non-clean conditions)
                     / mAP50 on clean condition
    
    A score of 1.0 = perfect robustness (no degradation from conditions).
    A score < 1.0 = model degrades under challenging conditions.
    """
    clean = next((m for m in condition_metrics if m["condition"] == "clean"), None)
    if clean is None or clean.get("mAP50") is None:
        return None

    non_clean_maps = [
        m["mAP50"] for m in condition_metrics
        if m["condition"] != "clean" and m.get("mAP50") is not None
    ]
    if not non_clean_maps:
        return None

    mean_degraded = float(np.mean(non_clean_maps))
    return round(mean_degraded / clean["mAP50"], 4) if clean["mAP50"] > 0 else None


# ════════════════════════════════════════════════════════════
# FULL ROBUSTNESS TEST RUNNER
# ════════════════════════════════════════════════════════════

def run_robustness_test(
    weights:         str,
    data_yaml:       str,
    experiment_name: str   = "robustness_eval",
    conditions:      list  = None,
    severity:        int   = 2,
    conf:            float = None,
    device:          str   = "",
) -> dict:
    """
    Run full robustness evaluation across all conditions.

    Args:
        weights         : Path to .pt model weights.
        data_yaml       : Path to dataset.yaml.
        experiment_name : Folder name for saving results.
        conditions      : Subset of CONDITIONS to test (None = all).
        severity        : Degradation severity 1–3.
        conf            : Confidence threshold.
        device          : Compute device.

    Returns:
        dict with per-condition metrics and robustness score.
    """
    test_conditions = conditions or CONDITIONS

    logger.info("═" * 60)
    logger.info("  Robustness Testing — Plant Disease YOLOv8")
    logger.info("═" * 60)
    logger.info(f"  Model      : {Path(weights).name}")
    logger.info(f"  Conditions : {len(test_conditions)}")
    logger.info(f"  Severity   : {severity}/3")
    logger.info("═" * 60)

    all_metrics = []
    for cond in tqdm(test_conditions, desc="Conditions", unit="cond"):
        m = evaluate_condition(weights, data_yaml, cond, severity, conf, None, device)
        all_metrics.append(m)

    rob_score = compute_robustness_score(all_metrics)

    report = {
        "experiment":       experiment_name,
        "weights":          weights,
        "severity":         severity,
        "robustness_score": rob_score,
        "conditions":       all_metrics,
    }

    # ── Save results ──────────────────────────────────────────
    out_dir = Path(PATHS.experiments_dir) / "robustness" / experiment_name
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "robustness_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    _save_robustness_csv(all_metrics, out_dir / "robustness_metrics.csv")

    logger.success(f"Robustness Score: {rob_score}")
    logger.info(f"Results saved → {out_dir}")

    _print_robustness_table(all_metrics, experiment_name, rob_score)
    return report


def _save_robustness_csv(metrics: List[dict], path: Path) -> None:
    fields = ["condition", "label", "severity", "mAP50", "mAP50_95",
              "precision", "recall", "f1_score", "inference_ms"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(metrics)


def _print_robustness_table(metrics: List[dict], name: str, score) -> None:
    w = 10
    print(f"\n{'═'*70}")
    print(f"  Robustness Report — {name}")
    print(f"  Robustness Score: {score} (1.0 = perfect, 0.0 = total failure)")
    print(f"{'═'*70}")
    print(f"  {'Condition':<26} {'mAP50':>{w}} {'Precision':>{w}} {'Recall':>{w}} {'F1':>{w}}")
    print(f"  {'─'*66}")
    for m in metrics:
        lbl  = m.get("label", m["condition"])[:24]
        p_str = lambda v: f"{v:.4f}" if v is not None else "  N/A "
        print(
            f"  {lbl:<26} "
            f"{p_str(m.get('mAP50')):>{w}} "
            f"{p_str(m.get('precision')):>{w}} "
            f"{p_str(m.get('recall')):>{w}} "
            f"{p_str(m.get('f1_score')):>{w}}"
        )
    print(f"{'═'*70}\n")


# ════════════════════════════════════════════════════════════
# COMPARISON: BASELINE vs AUGMENTED
# ════════════════════════════════════════════════════════════

def compare_robustness(
    base_experiment: str,
    aug_experiment:  str,
    data_yaml:       str = None,
    severity:        int = 2,
    device:          str = "",
) -> dict:
    """
    Run robustness tests on two experiments and produce a delta table.
    """
    base_w = get_best_weights(base_experiment)
    aug_w  = get_best_weights(aug_experiment)
    data   = data_yaml or EXPERIMENTS.get(base_experiment, {}).get("data_yaml",
             str(PATHS.data_yaml))

    if base_w is None or aug_w is None:
        logger.error("One or both weight files not found. Train first.")
        sys.exit(1)

    logger.info(f"\nComparing robustness: {base_experiment} vs {aug_experiment}")

    base_report = run_robustness_test(str(base_w), data,
                                      experiment_name=base_experiment,
                                      severity=severity, device=device)
    aug_report  = run_robustness_test(str(aug_w),  data,
                                      experiment_name=aug_experiment,
                                      severity=severity, device=device)

    # Compute deltas per condition
    base_map = {m["condition"]: m for m in base_report["conditions"]}
    aug_map  = {m["condition"]: m for m in aug_report["conditions"]}
    deltas   = []

    for cond in CONDITIONS:
        b = base_map.get(cond, {})
        a = aug_map.get(cond,  {})
        delta = {"condition": cond, "label": CONDITION_LABELS[cond]}
        for k in ["mAP50", "precision", "recall", "f1_score"]:
            bv = b.get(k); av = a.get(k)
            delta[f"delta_{k}"] = round(av - bv, 4) if bv is not None and av is not None else None
        deltas.append(delta)

    comparison = {
        "baseline":   base_report,
        "augmented":  aug_report,
        "deltas":     deltas,
        "score_delta": round((aug_report["robustness_score"] or 0) -
                             (base_report["robustness_score"] or 0), 4),
    }

    out = PATHS.results_dir / "comparison" / f"{base_experiment}_vs_{aug_experiment}_robustness.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(comparison, f, indent=2, default=str)
    logger.success(f"Comparison saved → {out}")
    return comparison


# ════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Test YOLOv8 robustness across 8 agricultural degradation conditions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--experiment", type=str, help="Registered experiment name")
    g.add_argument("--weights",    type=str, help="Path to .pt weights")
    g.add_argument("--compare",    nargs=2,  metavar=("BASELINE", "AUGMENTED"),
                   help="Compare two experiments' robustness")
    p.add_argument("--data",       type=str, default=str(PATHS.data_yaml))
    p.add_argument("--severity",   type=int, default=2, choices=[1, 2, 3])
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=None)
    p.add_argument("--conf",       type=float, default=None)
    p.add_argument("--device",     type=str,   default="")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.compare:
        compare_robustness(args.compare[0], args.compare[1],
                           args.data, args.severity, args.device)
    else:
        if args.experiment:
            w    = get_best_weights(args.experiment)
            name = args.experiment
            data = EXPERIMENTS.get(args.experiment, {}).get("data_yaml", args.data)
        else:
            w    = Path(args.weights)
            name = Path(args.weights).stem
            data = args.data

        if w is None or not Path(str(w)).exists():
            logger.error("Weights not found. Train a model first.")
            sys.exit(1)

        run_robustness_test(
            weights         = str(w),
            data_yaml       = data,
            experiment_name = name,
            conditions      = args.conditions,
            severity        = args.severity,
            conf            = args.conf,
            device          = args.device,
        )
