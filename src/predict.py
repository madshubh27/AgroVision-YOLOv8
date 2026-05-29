"""
predict.py  (v2 — config-integrated)
─────────────────────────────────────────────────────────────
Inference script for plant disease detection using trained YOLOv8.

Features
────────
  ✔ Resolves weights from experiment registry (config.py)
  ✔ Annotates images with colour-coded bounding boxes (OpenCV)
  ✔ Saves annotated images + CSV detection log
  ✔ Supports single image, folder, and video input
  ✔ Streams predictions (memory efficient for large folders)
  ✔ Google Colab compatible

Usage
─────
  # Predict using a registered experiment's best weights
  python src/predict.py \
      --experiment yolov8n_augmented \
      --source     datasets/test/images \
      --save

  # Predict using explicit weights path
  python src/predict.py \
      --weights models/weights/yolov8n_augmented_best.pt \
      --source  path/to/image_or_folder \
      --conf    0.30

  # Video input
  python src/predict.py \
      --experiment yolov8s_augmented \
      --source     field_video.mp4 \
      --save

  # Google Colab
  !python src/predict.py \
      --experiment yolov8n_augmented \
      --source /content/test_images \
      --output /content/results/predictions

Author  : Your Name
Project : Plant Disease YOLOv8
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from loguru import logger
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from config import PATHS, EVAL_CFG, EXPERIMENTS, get_best_weights


# ════════════════════════════════════════════════════════════
# COLOUR PALETTE
# ════════════════════════════════════════════════════════════

_PALETTE_BGR = [
    (  0, 200,   0),   # 0  Healthy       → Green
    (  0,   0, 220),   # 1  Bacterial Spot → Red
    (  0, 130, 255),   # 2  Early Blight   → Orange
    (255,   0,   0),   # 3  Late Blight    → Blue
    (200,   0, 180),   # 4  Leaf Mold      → Purple
    (  0, 230, 230),   # 5  Septoria       → Yellow
    (220, 190,   0),   # 6  Spider Mites   → Cyan
    (180,  80, 255),   # 7  Target Spot    → Pink
    (130, 230,  50),   # 8  TYLCV          → Lime
    (  0, 150, 255),   # 9  Mosaic Virus   → Amber
]

def _colour(cls_id: int) -> Tuple[int, int, int]:
    return _PALETTE_BGR[cls_id % len(_PALETTE_BGR)]


# ════════════════════════════════════════════════════════════
# ANNOTATION
# ════════════════════════════════════════════════════════════

def annotate_image(
    image:       np.ndarray,
    boxes,
    class_names: Dict[int, str],
    min_conf:    float = 0.0,
) -> Tuple[np.ndarray, List[dict]]:
    """
    Draw bounding boxes and labels on a BGR image.

    Args:
        image       : Original BGR numpy array.
        boxes       : Ultralytics Boxes object.
        class_names : {class_id: class_name} mapping.
        min_conf    : Skip boxes below this confidence.

    Returns:
        (annotated_image, list_of_detection_dicts)
    """
    ann     = image.copy()
    records = []

    for box in boxes:
        conf   = float(box.conf[0])
        if conf < min_conf:
            continue

        cls_id = int(box.cls[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        colour = _colour(cls_id)
        label  = class_names.get(cls_id, f"cls{cls_id}")
        text   = f"{label}  {conf:.2f}"

        # Box
        cv2.rectangle(ann, (x1, y1), (x2, y2), colour, thickness=2)

        # Label background
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale, thick = 0.55, 1
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        cv2.rectangle(ann, (x1, y1 - th - 8), (x1 + tw + 4, y1), colour, -1)
        cv2.putText(ann, text, (x1 + 2, y1 - 3),
                    font, scale, (255, 255, 255), thick, cv2.LINE_AA)

        records.append({
            "class_id":   cls_id,
            "class_name": label,
            "confidence": round(conf, 4),
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "width": x2 - x1, "height": y2 - y1,
        })

    return ann, records


# ════════════════════════════════════════════════════════════
# PREDICTION RUNNER
# ════════════════════════════════════════════════════════════

def run_prediction(
    weights:     str,
    source:      str,
    conf:        float  = None,
    iou:         float  = None,
    imgsz:       int    = 640,
    device:      str    = "",
    save:        bool   = True,
    save_csv:    bool   = True,
    show:        bool   = False,
    output_dir:  str    = None,
    experiment_name: str = "predict",
) -> List[dict]:
    """
    Run YOLOv8 inference on images or video.

    Args:
        weights    : Path to .pt weights file.
        source     : Image, folder, or video path.
        conf       : Confidence threshold.
        iou        : NMS IoU threshold.
        imgsz      : Inference image size.
        device     : Compute device.
        save       : Save annotated images.
        save_csv   : Export CSV detection log.
        show       : Show predictions (needs display).
        output_dir : Where to save outputs.
        experiment_name : Used in output file names.

    Returns:
        List of detection record dicts.
    """
    conf_val  = conf   if conf   is not None else EVAL_CFG.conf_threshold
    iou_val   = iou    if iou    is not None else EVAL_CFG.iou_threshold
    out_path  = Path(output_dir or str(PATHS.predictions_dir))
    out_img_d = out_path / experiment_name / "images"
    out_img_d.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 55)
    logger.info(f"  Plant Disease Inference")
    logger.info(f"  Weights    : {Path(weights).name}")
    logger.info(f"  Source     : {source}")
    logger.info(f"  Conf / IoU : {conf_val} / {iou_val}")
    logger.info(f"  Output     : {out_path}")
    logger.info("=" * 55)

    model       = YOLO(weights)
    class_names = model.names  # {0: 'Healthy', …}

    all_records = []
    n_images    = 0
    n_detections= 0

    results = model.predict(
        source  = source,
        conf    = conf_val,
        iou     = iou_val,
        imgsz   = imgsz,
        device  = device or None,
        stream  = True,
        verbose = False,
    )

    for result in results:
        img_path = Path(result.path)
        image    = result.orig_img
        boxes    = result.boxes
        n_images += 1

        annotated, records = annotate_image(image, boxes, class_names)

        for r in records:
            r["image"] = img_path.name
            all_records.append(r)

        n_det = len(records)
        n_detections += n_det
        logger.info(f"  [{img_path.name}]  {n_det} detection(s)")

        if save:
            out_img = out_img_d / f"{img_path.stem}_pred.jpg"
            cv2.imwrite(str(out_img), annotated,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])

        if show:
            cv2.imshow("Plant Disease Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()

    # ── CSV export ────────────────────────────────────────────
    if save_csv and all_records:
        ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = out_path / experiment_name / f"detections_{ts}.csv"
        fields   = ["image", "class_id", "class_name", "confidence",
                    "x1", "y1", "x2", "y2", "width", "height"]
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(all_records)
        logger.info(f"CSV saved → {csv_path}")

    logger.success(
        f"Inference done — {n_images} images, "
        f"{n_detections} total detections."
    )
    return all_records


# ════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Run plant disease inference with a trained YOLOv8 model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # ── Weights source (choose one) ───────────────────────────
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--experiment", type=str,
                   choices=list(EXPERIMENTS.keys()),
                   help="Use best weights from this registered experiment")
    g.add_argument("--weights", type=str,
                   help="Direct path to .pt weights file")

    # ── Input ─────────────────────────────────────────────────
    p.add_argument("--source",  type=str, required=True,
                   help="Image file, image folder, or video path")

    # ── Inference settings ────────────────────────────────────
    p.add_argument("--conf",    type=float, default=None)
    p.add_argument("--iou",     type=float, default=None)
    p.add_argument("--imgsz",   type=int,   default=640)
    p.add_argument("--device",  type=str,   default="")

    # ── Output ────────────────────────────────────────────────
    p.add_argument("--save",    action="store_true", default=True,
                   help="Save annotated images")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--save-csv",action="store_true", default=True)
    p.add_argument("--show",    action="store_true")
    p.add_argument("--output",  type=str, default=None)

    return p.parse_args()


if __name__ == "__main__":
    PATHS.make_all()
    args = parse_args()

    # Resolve weights
    if args.experiment:
        w = get_best_weights(args.experiment)
        if w is None:
            logger.error(f"No weights found for '{args.experiment}'. Train first.")
            sys.exit(1)
        weights      = str(w)
        exp_name     = args.experiment
    else:
        weights      = args.weights
        exp_name     = "custom_predict"

    run_prediction(
        weights         = weights,
        source          = args.source,
        conf            = args.conf,
        iou             = args.iou,
        imgsz           = args.imgsz,
        device          = args.device,
        save            = args.save and not args.no_save,
        save_csv        = args.save_csv,
        show            = args.show,
        output_dir      = args.output,
        experiment_name = exp_name,
    )
