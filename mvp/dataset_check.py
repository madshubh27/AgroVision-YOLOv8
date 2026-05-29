"""
dataset_check.py  ·  MVP Step 2
═══════════════════════════════════════════════════════════════
Validates the MVP dataset before training.

Checks:
  ✓ Dataset folder structure
  ✓ Image ↔ label pairing
  ✓ YOLO annotation format (class 0–1, coords 0–1)
  ✓ Class distribution
  ✓ Empty / corrupted files
  ✓ Saves a visualisation grid  →  mvp/outputs/annotations_preview.jpg

Usage
─────
  python mvp/dataset_check.py
  python mvp/dataset_check.py --split train
  python mvp/dataset_check.py --no-viz   # skip visualisation
"""

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

MVP    = Path(__file__).resolve().parent
YAML   = MVP / "dataset" / "dataset.yaml"
NAMES  = ["Healthy", "Early_Blight"]
COLORS = {0: (50, 200, 50), 1: (50, 80, 220)}   # BGR: green / blue-red

OK  = lambda m: print(f"\033[92m  [✓] {m}\033[0m")
ERR = lambda m: print(f"\033[91m  [✗] {m}\033[0m")
WRN = lambda m: print(f"\033[93m  [!] {m}\033[0m")


# ════════════════════════════════════════════════════════════
# CHECKS
# ════════════════════════════════════════════════════════════

def check_structure() -> bool:
    ok = True
    for split in ["train", "val", "test"]:
        for sub in ["images", "labels"]:
            d = MVP / "dataset" / split / sub
            if d.exists():
                n = len(list(d.glob("*.jpg")) + list(d.glob("*.png"))) \
                    if sub=="images" else len(list(d.glob("*.txt")))
                OK(f"{split}/{sub}/  →  {n} files")
            else:
                ERR(f"{split}/{sub}/ NOT FOUND")
                ok = False
    return ok


def check_pairing(split: str) -> tuple:
    """Returns (img_list, n_missing_labels, n_orphan_labels)."""
    img_dir = MVP / "dataset" / split / "images"
    lbl_dir = MVP / "dataset" / split / "labels"
    IMG_EXT = {".jpg", ".jpeg", ".png"}

    if not img_dir.exists():
        return [], 0, 0

    imgs = {f.stem for f in img_dir.iterdir() if f.suffix.lower() in IMG_EXT}
    lbls = {f.stem for f in lbl_dir.glob("*.txt")}

    missing = imgs - lbls
    orphans = lbls - imgs

    if missing: ERR(f"{split}: {len(missing)} images have NO label → {list(missing)[:3]}")
    else:       OK(f"{split}: all images have matching labels")

    if orphans: WRN(f"{split}: {len(orphans)} orphan label files")

    all_imgs = [f for f in img_dir.iterdir() if f.suffix.lower() in IMG_EXT]
    return all_imgs, len(missing), len(orphans)


def check_labels(split: str) -> Counter:
    lbl_dir = MVP / "dataset" / split / "labels"
    if not lbl_dir.exists():
        return Counter()

    counter = Counter()
    issues  = []
    empty   = 0

    for txt in lbl_dir.glob("*.txt"):
        lines = [l.strip() for l in txt.read_text().splitlines() if l.strip()]
        if not lines:
            empty += 1
            continue
        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                issues.append(f"{txt.name}: too few fields")
                continue
            try:
                cls = int(parts[0])
                xc, yc, w, h = map(float, parts[1:5])
            except ValueError:
                issues.append(f"{txt.name}: non-numeric values")
                continue

            if cls not in (0, 1):
                issues.append(f"{txt.name}: invalid class {cls} (expected 0 or 1)")
            for v, n in [(xc,"xc"),(yc,"yc"),(w,"w"),(h,"h")]:
                if not (0 < v <= 1.0):
                    issues.append(f"{txt.name}: {n}={v:.3f} out of (0,1]")
            counter[cls] += 1

    if empty:   WRN(f"{split}: {empty} empty label files")
    if issues:
        ERR(f"{split}: {len(issues)} annotation issues")
        for i in issues[:5]:
            print(f"       {i}")
    else:
        OK(f"{split}: all annotations valid")

    total = sum(counter.values())
    for cls in sorted(counter):
        pct = 100 * counter[cls] / max(total, 1)
        bar = "█" * int(pct / 4)
        OK(f"  cls {cls} ({NAMES[cls]:<14}): {counter[cls]:>5} boxes  {pct:.1f}%  {bar}")

    # Critical: single-class check
    if len(counter) == 1:
        only = list(counter.keys())[0]
        ERR(f"ALL boxes are class {only}! This causes 'same prediction' bug.")
        ERR(f"Re-run: python mvp/setup_dataset.py")

    return counter


# ════════════════════════════════════════════════════════════
# VISUALISATION
# ════════════════════════════════════════════════════════════

def draw_boxes(img: np.ndarray, lbl_path: Path) -> np.ndarray:
    canvas = img.copy()
    h, w   = img.shape[:2]
    if not lbl_path.exists():
        cv2.putText(canvas, "NO LABEL", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
        return canvas
    for line in lbl_path.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) < 5: continue
        try:
            cls = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:5])
        except: continue
        x1 = int((xc - bw/2) * w);  y1 = int((yc - bh/2) * h)
        x2 = int((xc + bw/2) * w);  y2 = int((yc + bh/2) * h)
        color = COLORS.get(cls, (200,200,200))
        cv2.rectangle(canvas, (x1,y1), (x2,y2), color, 3)
        label = f"cls{cls} {NAMES[cls] if cls < len(NAMES) else '?'}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(canvas, (x1, y1-th-10), (x1+tw+6, y1), color, -1)
        cv2.putText(canvas, label, (x1+3, y1-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1, cv2.LINE_AA)
    return canvas


def save_preview(split: str = "train", n: int = 9) -> None:
    img_dir = MVP / "dataset" / split / "images"
    lbl_dir = MVP / "dataset" / split / "labels"
    IMG_EXT = {".jpg",".jpeg",".png"}

    all_imgs = [f for f in img_dir.iterdir() if f.suffix.lower() in IMG_EXT]
    if not all_imgs:
        WRN("No images to preview")
        return

    sample = random.sample(all_imgs, min(n, len(all_imgs)))
    cols   = 3
    rows   = (len(sample) + cols - 1) // cols
    cell   = 320
    grid   = np.zeros((rows*(cell+30), cols*cell, 3), dtype=np.uint8)

    for idx, img_path in enumerate(sample):
        row, col = idx // cols, idx % cols
        img = cv2.imread(str(img_path))
        if img is None: continue
        img = cv2.resize(img, (cell, cell))
        lbl = lbl_dir / (img_path.stem + ".txt")
        ann = draw_boxes(img, lbl)
        y0 = row*(cell+30);  y1 = y0+cell
        x0 = col*cell;       x1 = x0+cell
        grid[y0:y1, x0:x1] = ann
        # Filename bar
        cv2.rectangle(grid, (x0,y1), (x1,y1+30), (30,30,30), -1)
        cv2.putText(grid, img_path.name[:35], (x0+3, y1+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200,200,200), 1)

    out = MVP / "outputs" / "annotations_preview.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), grid)
    OK(f"Preview saved → {out}")


# ════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Validate MVP dataset before training.")
    parser.add_argument("--split",  default=None,
                        help="Check one split only: train/val/test")
    parser.add_argument("--no-viz", action="store_true")
    args = parser.parse_args()

    print("\n" + "═"*50)
    print("  MVP Dataset Checker")
    print("═"*50)

    if not (MVP/"dataset"/"dataset.yaml").exists():
        ERR("dataset.yaml not found — run setup_dataset.py first")
        print("    python mvp/setup_dataset.py")
        sys.exit(1)

    issues = 0

    # Structure
    print("\n── Folder Structure ──")
    if not check_structure():
        issues += 1

    # Per-split checks
    splits = [args.split] if args.split else ["train","val","test"]
    for split in splits:
        print(f"\n── {split.upper()} ──")
        imgs, n_miss, n_orphan = check_pairing(split)
        counter = check_labels(split)
        issues += n_miss + (1 if len(counter) < 2 else 0)

    # Visualisation
    if not args.no_viz:
        print("\n── Annotation Preview ──")
        save_preview("train")

    # Summary
    print("\n" + "═"*50)
    if issues == 0:
        print("\033[92m  ALL CHECKS PASSED — ready to train!\033[0m")
        print("  Next: python mvp/train.py")
    else:
        print(f"\033[91m  {issues} issue(s) found. Fix before training.\033[0m")
        print("  → Re-run: python mvp/setup_dataset.py")
    print()


if __name__ == "__main__":
    main()
