"""
sanity_check_experiment.py
═══════════════════════════════════════════════════════════════
Minimal sanity-check experiment.

Uses only 20 perfectly labeled images from 2 classes to verify
the YOLOv8 training pipeline works end-to-end before full training.

If this works → your training pipeline is correct (dataset issue)
If this fails  → training config / environment issue

Usage
─────
  python debug/sanity_check_experiment.py
  python debug/sanity_check_experiment.py --epochs 5
  python debug/sanity_check_experiment.py --from-existing  # Use real dataset subset
"""

import argparse
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

BOLD = "\033[1m"; GRN = "\033[92m"; RED = "\033[91m"; YEL = "\033[93m"; RST = "\033[0m"


# ════════════════════════════════════════════════════════════
# SYNTHETIC DATA GENERATOR (2 classes, 20 images)
# ════════════════════════════════════════════════════════════

def _draw_spot(img: np.ndarray, cls: int):
    """
    cls 0 → circular brown spots (Early Blight)
    cls 1 → irregular yellow patches (Mosaic)
    Returns (img, label_line)
    """
    h, w = img.shape[:2]
    if cls == 0:
        # Brown circular spot
        cx = random.randint(w//4, 3*w//4)
        cy = random.randint(h//4, 3*h//4)
        r  = random.randint(25, 55)
        cv2.circle(img, (cx,cy), r, (30, 60, 140), -1)   # dark brown BGR
        cv2.circle(img, (cx,cy), r-5, (20, 40, 100), 2)
    else:
        # Yellow mosaic patch
        cx = random.randint(w//4, 3*w//4)
        cy = random.randint(h//4, 3*h//4)
        pw = random.randint(60, 120)
        ph = random.randint(40,  90)
        x1, y1 = cx-pw//2, cy-ph//2
        x2, y2 = cx+pw//2, cy+ph//2
        cv2.rectangle(img, (x1,y1), (x2,y2), (0, 215, 255), -1)

    # YOLO format
    xc = cx / w;   yc = cy / h
    bw = (2*r if cls==0 else pw) / w
    bh = (2*r if cls==0 else ph) / h
    xc = max(0.01, min(0.99, xc))
    yc = max(0.01, min(0.99, yc))
    bw = max(0.01, min(0.99, bw))
    bh = max(0.01, min(0.99, bh))
    return img, f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"


def generate_synthetic_dataset(out_dir: Path, n_per_class: int = 10) -> Path:
    """Create a tiny synthetic dataset with guaranteed correct annotations."""
    print(f"\n{BOLD}Generating synthetic sanity-check dataset…{RST}")
    names_map = {0: "Early_Blight_Sim", 1: "Mosaic_Sim"}

    for split in ["train", "val"]:
        (out_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    idx = 0
    for split, n_imgs in [("train", n_per_class * 2), ("val", n_per_class // 2)]:
        for i in range(n_imgs):
            cls = i % 2           # Alternate classes
            # Green leaf base
            img = np.ones((416, 416, 3), dtype=np.uint8) * np.array(
                [random.randint(30,70),
                 random.randint(80,150),
                 random.randint(20,60)], dtype=np.uint8
            )
            # Add texture noise
            noise = np.random.randint(-15, 15, img.shape, dtype=np.int16)
            img   = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

            img, label = _draw_spot(img, cls)

            fname = f"sanity_{split}_{idx:04d}_cls{cls}"
            cv2.imwrite(str(out_dir/split/"images"/f"{fname}.jpg"), img)
            (out_dir/split/"labels"/f"{fname}.txt").write_text(label + "\n")
            idx += 1

    # dataset.yaml
    yaml_cfg = {
        "path":  str(out_dir),
        "train": "train/images",
        "val":   "val/images",
        "nc":    2,
        "names": [names_map[0], names_map[1]],
    }
    yaml_path = out_dir / "sanity_dataset.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(yaml_cfg, f)

    total = n_per_class * 2 + n_per_class // 2
    print(f"  {GRN}Created {total} synthetic images in {out_dir}{RST}")
    print(f"  Classes: {names_map}")
    print(f"  YAML:    {yaml_path}")
    return yaml_path


def pick_subset_from_real(yaml_path: str, out_dir: Path,
                          n: int = 10) -> Path:
    """Pick n real images per class from the actual dataset."""
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)

    base = Path(cfg.get("path", ROOT))
    if not base.is_absolute():
        base = ROOT / base

    nc    = int(cfg.get("nc", 1))
    names = cfg.get("names", [])

    rel     = cfg.get("train", "train")
    img_dir = base / rel / "images" if not rel.endswith("images") else base/rel
    lbl_dir = Path(str(img_dir).replace("images","labels"))

    if not img_dir.exists():
        print(f"{RED}train/images not found: {img_dir}{RST}")
        return None

    # Group images by dominant class
    cls_images = {c: [] for c in range(nc)}
    IMG_EXT = {".jpg",".jpeg",".png",".bmp"}
    for img_f in img_dir.iterdir():
        if img_f.suffix.lower() not in IMG_EXT: continue
        lbl_f = lbl_dir / (img_f.stem + ".txt")
        if not lbl_f.exists(): continue
        lines = [l for l in lbl_f.read_text().strip().splitlines() if l.strip()]
        if not lines: continue
        classes = [int(l.split()[0]) for l in lines if l.split()]
        if not classes: continue
        dominant = max(set(classes), key=classes.count)
        if dominant < nc:
            cls_images[dominant].append((img_f, lbl_f))

    available = {c: imgs for c, imgs in cls_images.items() if imgs}
    if not available:
        print(f"{RED}No labelled images found in {img_dir}{RST}")
        return None

    use_classes = sorted(available.keys())[:2]   # Take 2 classes max

    for split in ["train","val"]:
        (out_dir/split/"images").mkdir(parents=True, exist_ok=True)
        (out_dir/split/"labels").mkdir(parents=True, exist_ok=True)

    idx = 0
    for cls in use_classes:
        pool  = cls_images[cls]
        chosen = random.sample(pool, min(n, len(pool)))
        for i, (img_f, lbl_f) in enumerate(chosen):
            split = "train" if i < max(1, int(0.8 * len(chosen))) else "val"
            fname = f"subset_{cls}_{idx:04d}"
            shutil.copy2(img_f, out_dir/split/"images"/f"{fname}{img_f.suffix}")
            shutil.copy2(lbl_f, out_dir/split/"labels"/f"{fname}.txt")
            idx += 1

    new_nc    = len(use_classes)
    new_names = [names[c] if c < len(names) else f"class_{c}" for c in use_classes]

    yaml_cfg = {
        "path":  str(out_dir),
        "train": "train/images",
        "val":   "val/images",
        "nc":    new_nc,
        "names": new_names,
    }
    yaml_path_out = out_dir / "sanity_dataset.yaml"
    with open(yaml_path_out, "w") as f:
        yaml.dump(yaml_cfg, f)

    print(f"  {GRN}Subset: {idx} images, classes {use_classes} → {new_names}{RST}")
    print(f"  YAML: {yaml_path_out}")
    return yaml_path_out


# ════════════════════════════════════════════════════════════
# TRAIN SANITY EXPERIMENT
# ════════════════════════════════════════════════════════════

def run_sanity_train(yaml_path: Path, out_dir: Path, epochs: int = 5) -> dict:
    try:
        from ultralytics import YOLO
    except ImportError:
        print(f"{RED}ultralytics not installed. Activate venv first.{RST}")
        sys.exit(1)

    print(f"\n{BOLD}{'═'*55}{RST}")
    print(f"{BOLD}  Running {epochs}-epoch sanity training…{RST}")
    print(f"{BOLD}{'═'*55}{RST}")
    print(f"  YAML:   {yaml_path}")
    print(f"  Output: {out_dir/'sanity_train'}\n")

    model  = YOLO("yolov8n.pt")       # tiny pre-trained weights
    result = model.train(
        data       = str(yaml_path),
        epochs     = epochs,
        imgsz      = 416,
        batch      = 4,
        workers    = 0,
        project    = str(out_dir),
        name       = "sanity_train",
        exist_ok   = True,
        verbose    = True,
        pretrained = True,
        patience   = epochs,          # Don't early-stop
        plots      = False,
    )

    # Check final mAP
    metrics = result.results_dict
    map50   = metrics.get("metrics/mAP50(B)", 0)
    map5095 = metrics.get("metrics/mAP50-95(B)", 0)

    print(f"\n{BOLD}  Sanity Experiment Result:{RST}")
    print(f"  mAP@50      : {map50:.4f}")
    print(f"  mAP@50-95   : {map5095:.4f}")

    if map50 > 0.30:
        print(f"\n  {GRN}✓ Sanity check PASSED — model learned from data.{RST}")
        print(f"  {GRN}  Root cause is likely in your full dataset annotations.{RST}")
        diag = "PASSED"
    elif map50 > 0.05:
        print(f"\n  {YEL}⚠ Partial learning detected. May need more epochs or data.{RST}")
        diag = "PARTIAL"
    else:
        print(f"\n  {RED}✗ mAP near 0 — training pipeline issue!{RST}")
        print(f"  {RED}  Check: GPU availability, YAML format, image quality.{RST}")
        diag = "FAILED"

    report = {
        "sanity_check": diag,
        "map50": round(float(map50), 4),
        "map50_95": round(float(map5095), 4),
        "epochs": epochs,
        "yaml": str(yaml_path),
    }

    rp = out_dir / "sanity_result.json"
    rp.write_text(json.dumps(report, indent=2))
    print(f"\n  Result saved → {rp}")
    return report


# ════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Sanity-check experiment with 20 images / 2 classes.")
    parser.add_argument("--epochs",       type=int, default=5)
    parser.add_argument("--from-existing",action="store_true",
                        help="Use subset of real dataset instead of synthetic")
    parser.add_argument("--real-data",    default=str(ROOT/"configs"/"dataset.yaml"),
                        help="Path to real dataset.yaml (used with --from-existing)")
    parser.add_argument("--keep",         action="store_true",
                        help="Don't delete temp dataset after run")
    args = parser.parse_args()

    print(f"\n{BOLD}{'═'*55}{RST}")
    print(f"{BOLD}  YOLOv8 Sanity Check Experiment{RST}")
    print(f"{BOLD}{'═'*55}{RST}")

    out_dir = ROOT / "debug" / "sanity_experiment"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.from_existing and Path(args.real_data).exists():
        print(f"\n{YEL}Mode: subset of real dataset{RST}")
        yaml_path = pick_subset_from_real(args.real_data, out_dir, n=10)
    else:
        print(f"\n{YEL}Mode: synthetic generated data{RST}")
        yaml_path = generate_synthetic_dataset(out_dir, n_per_class=10)

    if yaml_path is None:
        print(f"{RED}Could not create dataset. Exiting.{RST}")
        sys.exit(1)

    result = run_sanity_train(yaml_path, out_dir, args.epochs)

    if not args.keep and result["sanity_check"] != "FAILED":
        # Clean up large run files but keep images and result
        run_dir = out_dir / "sanity_train"
        for d in ["weights"]:
            shutil.rmtree(run_dir / d, ignore_errors=True)

    print(f"\n{BOLD}Next steps:{RST}")
    if result["sanity_check"] == "PASSED":
        print("  ✓ Training pipeline works. Your FULL dataset has annotation errors.")
        print("  → Run: python debug/debug_dataset.py --data configs/dataset.yaml")
        print("  → Run: python debug/check_annotations.py --full")
    elif result["sanity_check"] == "FAILED":
        print("  ✗ Even synthetic data failed. Environment issue:")
        print("  → Check GPU/CPU: python -c \"import torch; print(torch.cuda.is_available())\"")
        print("  → Reinstall:     pip install ultralytics --upgrade")
    else:
        print("  → Increase --epochs or check dataset quality.")


if __name__ == "__main__":
    main()
