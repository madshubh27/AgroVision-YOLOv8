"""
predict.py  ·  MVP Step 4
═══════════════════════════════════════════════════════════════
Runs inference on test images using the trained YOLOv8s MVP model.

Features:
  - Supports custom weight loading (default: mvp/runs/plant_disease_mvp/weights/best.pt)
  - Draws custom colored bounding boxes, labels, and confidence overlays
  - Saves annotated detection results to mvp/outputs/
  - Outputs summary statistics to terminal

Usage
─────
  python mvp/predict.py
  python mvp/predict.py --weights mvp/runs/plant_disease_mvp/weights/best.pt --conf 0.3
  python mvp/predict.py --source mvp/dataset/test/images/
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

# MVP path setup
MVP = Path(__file__).resolve().parent
ROOT = MVP.parent

# ANSI colors
GRN = "\033[92m"; YEL = "\033[93m"; RED = "\033[91m"; BOLD = "\033[1m"; RST = "\033[0m"

# Visualization configurations
NAMES = ["Healthy", "Early_Blight"]
COLORS = {
    0: (46, 204, 113),  # Green for Healthy (BGR)
    1: (41, 128, 185)   # Brownish Orange for Early Blight (BGR)
}


def draw_custom_predictions(img_path: Path, results, output_path: Path):
    """Draw custom colored bounding boxes and labels based on prediction results."""
    img = cv2.imread(str(img_path))
    if img is None:
        return False

    h, w, _ = img.shape
    boxes = results[0].boxes

    for box in boxes:
        # Bounding box coordinates
        xyxy = box.xyxy[0].cpu().numpy().astype(int)
        x1, y1, x2, y2 = xyxy

        # Class ID and confidence
        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())

        class_name = NAMES[cls_id] if cls_id < len(NAMES) else f"Class_{cls_id}"
        color = COLORS.get(cls_id, (200, 200, 200))

        # Draw bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)

        # Draw text label overlay
        label = f"{class_name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x1, y1 - th - 12), (x1 + tw + 6, y1), color, -1)
        cv2.putText(img, label, (x1 + 3, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.imwrite(str(output_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return len(boxes)


def main():
    parser = argparse.ArgumentParser(description="Predict using YOLOv8s MVP weights.")
    parser.add_argument("--weights", default=str(MVP / "runs" / "plant_disease_mvp" / "weights" / "best.pt"),
                        help="Path to trained model weights (.pt)")
    parser.add_argument("--source", default=str(MVP / "dataset" / "test" / "images"),
                        help="Path to an image or folder of images for inference")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold for detection")
    args = parser.parse_args()

    print(f"\n{BOLD}{'═'*60}{RST}")
    print(f"{BOLD}  YOLOv8 MVP Predictor Pipeline  {RST}")
    print(f"{BOLD}{'═'*60}{RST}\n")

    try:
        from ultralytics import YOLO
    except ImportError:
        print(f"{RED}Error: 'ultralytics' package not found. Run pip install ultralytics first.{RST}")
        sys.exit(1)

    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"{RED}Error: Trained weights file not found: {weights_path}{RST}")
        print("Please train your model first: python mvp/train.py")
        sys.exit(1)

    source_path = Path(args.source)
    if not source_path.exists():
        print(f"{RED}Error: Inference source path does not exist: {source_path}{RST}")
        sys.exit(1)

    # Initialize model
    print(f"Loading trained weights: {weights_path}...")
    model = YOLO(str(weights_path))

    # Resolve input source
    IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if source_path.is_file():
        image_paths = [source_path]
    else:
        image_paths = [f for f in source_path.iterdir() if f.suffix.lower() in IMG_EXT]

    if not image_paths:
        print(f"{RED}No valid images found for prediction.{RST}")
        sys.exit(1)

    output_dir = MVP / "outputs"
    output_dir.mkdir(exist_ok=True)

    print(f"\nStarting inference on {len(image_paths)} images (confidence threshold: {args.conf})...\n")

    total_detections = 0
    for img_path in image_paths:
        results = model.predict(source=str(img_path), conf=args.conf, verbose=False)
        out_path = output_dir / f"prediction_{img_path.name}"
        num_detections = draw_custom_predictions(img_path, results, out_path)

        # Print detection status
        print(f"  Processed: {img_path.name:<30} | Detections: {num_detections:>2} | Saved: {out_path.name}")
        total_detections += num_detections

    print(f"\n{GRN}🎉 Inference Finished Successfully!{RST}")
    print(f"  Processed Images : {len(image_paths)}")
    print(f"  Total Detections : {total_detections}")
    print(f"  Outputs Saved To : {output_dir}\n")


if __name__ == "__main__":
    main()
