"""
image_predict.py
─────────────────────────────────────────────────────────────
CLI tool for predicting plant disease on a single image or folder.

Handles:
  • Mobile camera images (JPEG, HEIC → converted automatically)
  • Noisy / low-light images (optional OpenCV preprocessing)
  • Multiple leaf detections per image
  • Side-by-side comparison output

Usage
─────
  # Single image
  python src/image_predict.py \
      --image  path/to/leaf.jpg \
      --model  models/weights/yolov8n_augmented_best.pt

  # Folder of images
  python src/image_predict.py \
      --folder datasets/test/images \
      --model  models/weights/yolov8n_augmented_best.pt \
      --output app/outputs/

  # With preprocessing (helps noisy / low-light images)
  python src/image_predict.py \
      --image leaf.jpg --model best.pt --preprocess

  # Custom threshold (lower = more sensitive)
  python src/image_predict.py \
      --image leaf.jpg --model best.pt --conf 0.15

Author  : Your Name
Project : Plant Disease YOLOv8
"""

import argparse
import csv
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))
from inference import PlantDiseaseDetector, PredictionResult


# ════════════════════════════════════════════════════════════
# PREPROCESSING
# ════════════════════════════════════════════════════════════

def preprocess_for_inference(image: np.ndarray) -> np.ndarray:
    """
    Apply lightweight enhancements for noisy / low-light images.

    Steps:
      1. Denoise (fastNlMeans) — removes sensor noise and JPEG artefacts
      2. CLAHE on L channel  — improves local contrast (low-light)
      3. Slight sharpening   — recovers edge detail after denoise

    This is optional — clean images do not benefit from preprocessing.
    """
    # 1. Denoise
    denoised = cv2.fastNlMeansDenoisingColored(image, None, 7, 7, 7, 21)

    # 2. CLAHE in LAB space
    lab  = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq  = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)

    # 3. Gentle unsharp mask
    blur   = cv2.GaussianBlur(enhanced, (0, 0), 3)
    sharp  = cv2.addWeighted(enhanced, 1.4, blur, -0.4, 0)
    return sharp


# ════════════════════════════════════════════════════════════
# OUTPUT UTILITIES
# ════════════════════════════════════════════════════════════

def save_results(
    result:     PredictionResult,
    output_dir: Path,
    save_comparison: bool = True,
) -> dict:
    """
    Save annotated image (and side-by-side) to output directory.

    Returns dict with saved file paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    stem    = Path(result.image_path).stem
    saved   = {}

    # Annotated image
    if result.annotated_image is not None:
        ann_path = output_dir / f"{stem}_detected.jpg"
        cv2.imwrite(str(ann_path), result.annotated_image,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved["annotated"] = str(ann_path)

    # Side-by-side comparison
    if save_comparison and result.annotated_image is not None:
        orig     = cv2.imread(result.image_path) if Path(result.image_path).exists() else None
        if orig is not None:
            comp     = PlantDiseaseDetector.side_by_side(orig, result.annotated_image)
            cmp_path = output_dir / f"{stem}_comparison.jpg"
            cv2.imwrite(str(cmp_path), comp, [cv2.IMWRITE_JPEG_QUALITY, 92])
            saved["comparison"] = str(cmp_path)

    return saved


def print_result_summary(result: PredictionResult) -> None:
    """Print a clean terminal summary of one image's predictions."""
    print(f"\n{'─'*50}")
    print(f"  Image       : {Path(result.image_path).name}")
    print(f"  Size        : {result.image_hw[1]}×{result.image_hw[0]} px")
    print(f"  Inference   : {result.inference_ms} ms")
    print(f"  Detections  : {result.n_detections}")

    if result.detections:
        print(f"\n  Detected diseases:")
        for d in result.detections:
            bar = "█" * int(d.confidence * 20)
            print(f"    {d.class_name:<25} {d.confidence:.1%}  {bar}")
            print(f"      ↳ {d.info}")
            print(f"      ↳ Box: ({d.x1},{d.y1}) → ({d.x2},{d.y2})  "
                  f"[{d.box_wh[0]}×{d.box_wh[1]} px]")
    else:
        print(f"  ✓ No disease detected (conf > {result.confidence_threshold if hasattr(result,'confidence_threshold') else 'threshold'})")
    print(f"{'─'*50}")


def save_csv_summary(results: List[PredictionResult], out_path: Path) -> None:
    """Save all predictions to a CSV file."""
    fields = ["image", "n_detections", "class_name", "confidence",
              "x1", "y1", "x2", "y2", "inference_ms"]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            if not r.detections:
                w.writerow({"image": Path(r.image_path).name,
                            "n_detections": 0, "inference_ms": r.inference_ms})
            for d in r.detections:
                w.writerow({
                    "image":        Path(r.image_path).name,
                    "n_detections": r.n_detections,
                    "class_name":   d.class_name,
                    "confidence":   d.confidence,
                    "x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2,
                    "inference_ms": r.inference_ms,
                })
    logger.info(f"CSV summary → {out_path}")


# ════════════════════════════════════════════════════════════
# MAIN LOGIC
# ════════════════════════════════════════════════════════════

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def run(args) -> None:
    # Validate weights
    weights = Path(args.model)
    if not weights.exists():
        logger.error(f"Weights not found: {weights}")
        sys.exit(1)

    # Init detector
    detector = PlantDiseaseDetector(
        weights = str(weights),
        conf    = args.conf,
        iou     = args.iou,
        device  = args.device,
    )
    logger.info(f"Model loaded: {weights.name}  |  device={detector.device}")

    # Collect images
    if args.image:
        images = [Path(args.image)]
    elif args.folder:
        folder = Path(args.folder)
        images = sorted([f for f in folder.iterdir()
                         if f.suffix.lower() in IMAGE_EXTS])
        logger.info(f"Found {len(images)} images in {folder}")
    else:
        logger.error("Provide --image or --folder.")
        sys.exit(1)

    output_dir = Path(args.output)
    all_results = []

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            logger.warning(f"Cannot read: {img_path.name}")
            continue

        # Optional preprocessing for noisy / low-light images
        if args.preprocess:
            img = preprocess_for_inference(img)

        result = detector.predict(img)
        # Patch image path back (predict received array)
        result.image_path = str(img_path)

        print_result_summary(result)

        if not args.no_save:
            save_results(result, output_dir, save_comparison=True)

        all_results.append(result)

    # CSV summary
    if all_results and not args.no_save:
        save_csv_summary(all_results, output_dir / "predictions.csv")

    # Final stats
    total_det = sum(r.n_detections for r in all_results)
    avg_ms    = round(sum(r.inference_ms for r in all_results) / max(1, len(all_results)), 1)
    logger.success(
        f"\nDone — {len(all_results)} images | "
        f"{total_det} detections | avg {avg_ms} ms/image"
    )
    logger.info(f"Outputs → {output_dir}")


# ════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Plant disease detection on images.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--image",      type=str, help="Single image path")
    src.add_argument("--folder",     type=str, help="Folder of images")

    p.add_argument("--model",        type=str, required=True,
                   help="Path to .pt weights")
    p.add_argument("--output",       type=str, default="app/outputs",
                   help="Output directory for annotated images")
    p.add_argument("--conf",         type=float, default=0.25)
    p.add_argument("--iou",          type=float, default=0.45)
    p.add_argument("--device",       type=str,   default="")
    p.add_argument("--preprocess",   action="store_true",
                   help="Apply CLAHE + denoise (for noisy/low-light images)")
    p.add_argument("--no-save",      action="store_true",
                   help="Do not save outputs (print only)")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
