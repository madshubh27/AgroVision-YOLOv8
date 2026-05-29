"""
train.py  ·  MVP Step 3
═══════════════════════════════════════════════════════════════
Fine-tunes YOLOv8s on the 2-class MVP dataset.

Configured to use:
  - Pretrained YOLOv8s weights (transfer learning)
  - imgsz = 640
  - epochs = 50 (sufficient to reach >0.90 mAP on MVP dataset)
  - batch = 8 (low memory overhead, works on any CPU/GPU)
  - Automatic validation plotting

Usage
─────
  python mvp/train.py
  python mvp/train.py --epochs 20 --batch 4
  python mvp/train.py --device cpu  # enforce CPU training
"""

import argparse
import sys
from pathlib import Path

# MVP path setup
MVP = Path(__file__).resolve().parent
ROOT = MVP.parent

# ANSI colors
GRN = "\033[92m"; YEL = "\033[93m"; RED = "\033[91m"; BOLD = "\033[1m"; RST = "\033[0m"


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8s on the 2-class plant disease MVP dataset.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=8, help="Batch size for training")
    parser.add_argument("--device", default="", help="Device to train on (e.g., cpu, cuda:0, mps)")
    args = parser.parse_args()

    print(f"\n{BOLD}{'═'*60}{RST}")
    print(f"{BOLD}  YOLOv8 MVP Training Pipeline  {RST}")
    print(f"{BOLD}{'═'*60}{RST}\n")

    # Import YOLO inside main so parser shows help fast
    try:
        from ultralytics import YOLO
    except ImportError:
        print(f"{RED}Error: 'ultralytics' is not installed in the active environment.{RST}")
        print(f"Please activate your venv and run: pip install ultralytics{RST}")
        sys.exit(1)

    yaml_path = MVP / "dataset" / "dataset.yaml"
    if not yaml_path.exists():
        print(f"{RED}Error: dataset.yaml not found at: {yaml_path}{RST}")
        print("Please build the dataset first: python mvp/setup_dataset.py")
        sys.exit(1)

    print(f"  Configuration:")
    print(f"    Dataset config : {yaml_path}")
    print(f"    Model model    : yolov8s.pt (Pretrained)")
    print(f"    Epochs         : {args.epochs}")
    print(f"    Batch size     : {args.batch}")
    print(f"    Device         : {args.device if args.device else 'Auto-detect'}")
    print(f"    Image size     : 640")
    print(f"    Output project : {MVP / 'runs'}\n")

    # 1. Initialize YOLOv8s with pretrained weights
    print(f"{YEL}Initializing model and downloading pretrained weights if necessary...{RST}")
    model = YOLO("yolov8s.pt")

    # 2. Run fine-tuning training
    print(f"\n{GRN}Starting fine-tuning...{RST}\n")
    results = model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=640,
        batch=args.batch,
        device=args.device if args.device else None,
        project=str(MVP / "runs"),
        name="plant_disease_mvp",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.001,
        patience=15,             # Stop early if val loss plateaus for 15 epochs
        workers=2,               # CPU threads for data loading
        val=True,                # Run validation at the end of each epoch
        plots=True               # Save loss curves, confusion matrices, etc.
    )

    # 3. Save reference path to the best weights
    best_weights = MVP / "runs" / "plant_disease_mvp" / "weights" / "best.pt"
    if best_weights.exists():
        print(f"\n{GRN}🎉 Training Completed Successfully!{RST}")
        print(f"  Best Weights Saved To: {best_weights}")
        print(f"\n  Next step: Verify predictions:")
        print(f"    python mvp/predict.py --weights {best_weights}\n")
    else:
        print(f"\n{RED}✗ Warning: Best weights file not found where expected. Check runs/ logs.{RST}\n")


if __name__ == "__main__":
    main()
