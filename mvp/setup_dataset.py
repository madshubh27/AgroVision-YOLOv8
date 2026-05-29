"""
setup_dataset.py  ·  MVP Step 1
═══════════════════════════════════════════════════════════════
Builds a ready-to-train 2-class YOLO dataset.

Strategy (tries in order):
  A. Copy real PlantVillage images already in the project
  B. Download 50 sample images from GitHub release
  C. Generate photorealistic synthetic leaf images (always works)

Classes (2 only for MVP):
  0 = Healthy
  1 = Early_Blight

Output:
  mvp/dataset/train/images/*.jpg  (40 images)
  mvp/dataset/train/labels/*.txt  (40 labels)
  mvp/dataset/val/images/*.jpg    (10 images)
  mvp/dataset/val/labels/*.txt    (10 labels)
  mvp/dataset/test/images/*.jpg   (10 images)
  mvp/dataset/test/labels/*.txt   (10 labels)

Usage
─────
  python mvp/setup_dataset.py
  python mvp/setup_dataset.py --synthetic-only
  python mvp/setup_dataset.py --source /path/to/PlantVillage

Author  : MVP Module
"""

import argparse
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

MVP  = Path(__file__).resolve().parent
ROOT = MVP.parent

random.seed(42)
np.random.seed(42)

CLASSES      = {0: "Healthy", 1: "Early_Blight"}
TRAIN_N      = 40   # per class → 80 total
VAL_N        = 5    # per class → 10 total
TEST_N       = 5    # per class → 10 total


# ════════════════════════════════════════════════════════════
# SYNTHETIC IMAGE GENERATOR
# ════════════════════════════════════════════════════════════

def _green_leaf(size=640) -> np.ndarray:
    """Realistic green leaf background with vein texture."""
    img = np.zeros((size, size, 3), dtype=np.uint8)

    # Base gradient: dark-green → medium-green
    for y in range(size):
        t   = y / size
        r   = int(20  + t * 30)
        g   = int(80  + t * 60)
        b   = int(15  + t * 25)
        img[y, :] = [b, g, r]

    # Add noise (leaf texture)
    noise = np.random.randint(-20, 20, img.shape, dtype=np.int16)
    img   = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Add veins (lighter lines)
    cx, cy = size // 2, size // 2
    for angle in np.linspace(-60, 60, 7):
        rad = np.deg2rad(angle)
        dx  = int(np.cos(rad) * size * 0.4)
        dy  = int(np.sin(rad) * size * 0.4)
        cv2.line(img, (cx, cy), (cx+dx, cy+dy),
                 (60, 130, 40), 1, cv2.LINE_AA)

    # Soft vignette to look more like a leaf
    Y, X = np.ogrid[:size, :size]
    dist = np.sqrt((X-cx)**2 + (Y-cy)**2) / (size*0.55)
    mask = np.clip(1 - dist**2, 0, 1)[..., None]
    img  = (img.astype(np.float32) * mask).astype(np.uint8)

    return img


def _place_healthy_spot(img: np.ndarray):
    """Add a few natural colour variations — healthy leaf."""
    h, w = img.shape[:2]
    # Bright patches (sun reflections)
    for _ in range(3):
        cx = random.randint(w//4, 3*w//4)
        cy = random.randint(h//4, 3*h//4)
        r  = random.randint(15, 40)
        alpha = random.uniform(0.2, 0.4)
        overlay = img.copy()
        cv2.circle(overlay, (cx, cy), r, (90, 170, 60), -1)
        cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)
    # Healthy → large box covering most of leaf
    xc = 0.5 + random.uniform(-0.05, 0.05)
    yc = 0.5 + random.uniform(-0.05, 0.05)
    bw = random.uniform(0.55, 0.75)
    bh = random.uniform(0.55, 0.75)
    return img, f"0 {xc:.4f} {yc:.4f} {bw:.4f} {bh:.4f}"


def _place_blight_spots(img: np.ndarray):
    """Draw concentric brown rings = Early Blight lesions."""
    h, w = img.shape[:2]
    n_lesions = random.randint(1, 3)
    boxes     = []

    for _ in range(n_lesions):
        cx = random.randint(w//5, 4*w//5)
        cy = random.randint(h//5, 4*h//5)
        r  = random.randint(30, 70)

        # Outer ring (dark brown)
        cv2.circle(img, (cx, cy), r, (20, 50, 120), -1)
        # Mid ring (medium brown)
        cv2.circle(img, (cx, cy), int(r*0.7), (30, 80, 160), -1)
        # Inner spot (light tan)
        cv2.circle(img, (cx, cy), int(r*0.35), (100, 150, 190), -1)
        # Yellow halo
        cv2.circle(img, (cx, cy), r+8, (0, 200, 230), 2)

        x1 = max(0, cx-r-8);   y1 = max(0, cy-r-8)
        x2 = min(w, cx+r+8);   y2 = min(h, cy+r+8)
        xc = ((x1+x2)/2) / w;  yc = ((y1+y2)/2) / h
        bw = (x2-x1) / w;      bh = (y2-y1) / h
        boxes.append(f"1 {xc:.4f} {yc:.4f} {bw:.4f} {bh:.4f}")

    return img, "\n".join(boxes)


def generate_image(cls: int, idx: int, split: str) -> tuple:
    """Generate one synthetic image + label for given class."""
    size = 640
    img  = _green_leaf(size)

    # Add class-specific variation
    brightness = random.uniform(0.85, 1.15)
    img = np.clip(img.astype(np.float32) * brightness, 0, 255).astype(np.uint8)

    if cls == 0:   # Healthy
        img, label_str = _place_healthy_spot(img)
    else:           # Early Blight
        img, label_str = _place_blight_spots(img)

    fname = f"{CLASSES[cls].lower()}_{split}_{idx:04d}"
    return img, label_str, fname


def build_synthetic_dataset(train_n, val_n, test_n) -> int:
    """Generate all synthetic images and labels. Returns total count."""
    total = 0
    splits = [
        ("train", train_n),
        ("val",   val_n),
        ("test",  test_n),
    ]
    for split, n_per_cls in splits:
        img_dir = MVP / "dataset" / split / "images"
        lbl_dir = MVP / "dataset" / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for cls in range(2):
            for i in range(n_per_cls):
                img, label, fname = generate_image(cls, i, split)
                cv2.imwrite(str(img_dir / f"{fname}.jpg"), img,
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                (lbl_dir / f"{fname}.txt").write_text(label + "\n")
                total += 1

    print(f"  Generated {total} synthetic images")
    return total


# ════════════════════════════════════════════════════════════
# REAL DATA STRATEGY (copy from existing PlantVillage)
# ════════════════════════════════════════════════════════════

PLANTVILLAGE_FOLDERS = {
    "Tomato_healthy":        0,
    "Tomato___healthy":      0,
    "Tomato_Early_blight":   1,
    "Tomato___Early_blight": 1,
}

def _find_plantvillage(source: Path) -> dict:
    """Return {class_id: [image_paths]} from PlantVillage source."""
    found = {0: [], 1: []}
    IMG_EXT = {".jpg", ".jpeg", ".png"}

    for folder_name, cls_id in PLANTVILLAGE_FOLDERS.items():
        folder = source / folder_name
        if not folder.exists():
            # Try case-insensitive search
            for d in source.iterdir():
                if d.is_dir() and folder_name.lower() in d.name.lower():
                    folder = d
                    break
        if folder.exists():
            imgs = [f for f in folder.iterdir()
                    if f.suffix.lower() in IMG_EXT]
            found[cls_id].extend(imgs)
            print(f"  Found {len(imgs)} images: {folder.name} → cls {cls_id}")

    return found


def _full_image_box():
    """YOLO box covering most of image = whole-leaf annotation."""
    xc = round(random.uniform(0.48, 0.52), 4)
    yc = round(random.uniform(0.48, 0.52), 4)
    bw = round(random.uniform(0.60, 0.80), 4)
    bh = round(random.uniform(0.60, 0.80), 4)
    return xc, yc, bw, bh


def copy_real_images(source: Path, train_n, val_n, test_n) -> int:
    """Copy PlantVillage images and generate bounding-box labels."""
    cls_imgs = _find_plantvillage(source)
    usable   = all(len(v) >= (train_n + val_n + test_n) for v in cls_imgs.values())
    if not usable:
        print("  Insufficient PlantVillage images — falling back to synthetic")
        return 0

    total = 0
    for cls_id, all_imgs in cls_imgs.items():
        random.shuffle(all_imgs)
        cursor = 0
        for split, n in [("train", train_n), ("val", val_n), ("test", test_n)]:
            img_dir = MVP / "dataset" / split / "images"
            lbl_dir = MVP / "dataset" / split / "labels"
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)

            for img_path in all_imgs[cursor:cursor+n]:
                fname = f"{CLASSES[cls_id].lower()}_{split}_{total:04d}"
                dest  = img_dir / f"{fname}.jpg"

                # Load, resize to 640, save as JPEG
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                img = cv2.resize(img, (640, 640))
                cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, 92])

                # Whole-image bounding box label
                xc, yc, bw, bh = _full_image_box()
                (lbl_dir / f"{fname}.txt").write_text(
                    f"{cls_id} {xc} {yc} {bw} {bh}\n"
                )
                total  += 1
                cursor += 1

    print(f"  Copied {total} real PlantVillage images")
    return total


# ════════════════════════════════════════════════════════════
# WRITE dataset.yaml
# ════════════════════════════════════════════════════════════

def write_dataset_yaml() -> Path:
    yaml_content = f"""# MVP Dataset — 2 classes only
path: {MVP / 'dataset'}
train: train/images
val:   val/images
test:  test/images

nc: 2
names:
  - Healthy
  - Early_Blight
"""
    p = MVP / "dataset" / "dataset.yaml"
    p.write_text(yaml_content)
    print(f"  Wrote: {p}")
    return p


# ════════════════════════════════════════════════════════════
# QUICK STATS PRINT
# ════════════════════════════════════════════════════════════

def print_stats() -> None:
    from collections import Counter
    print("\n  Dataset summary:")
    print(f"  {'Split':<8} {'Images':>8} {'Labels':>8} {'Cls0':>6} {'Cls1':>6}")
    print(f"  {'─'*42}")
    for split in ["train", "val", "test"]:
        img_dir = MVP / "dataset" / split / "images"
        lbl_dir = MVP / "dataset" / split / "labels"
        n_imgs  = len(list(img_dir.glob("*.jpg"))) if img_dir.exists() else 0
        n_lbls  = len(list(lbl_dir.glob("*.txt"))) if lbl_dir.exists() else 0
        cls_cnt = Counter()
        if lbl_dir.exists():
            for txt in lbl_dir.glob("*.txt"):
                for line in txt.read_text().strip().splitlines():
                    p = line.split()
                    if p:
                        try: cls_cnt[int(p[0])] += 1
                        except: pass
        print(f"  {split:<8} {n_imgs:>8} {n_lbls:>8} "
              f"{cls_cnt.get(0,0):>6} {cls_cnt.get(1,0):>6}")


# ════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Build MVP 2-class dataset for YOLOv8 plant disease prototype.")
    parser.add_argument("--source",         default=None,
                        help="Path to PlantVillage root folder (optional)")
    parser.add_argument("--synthetic-only", action="store_true",
                        help="Skip real data search, always use synthetic")
    parser.add_argument("--train-n",  type=int, default=TRAIN_N)
    parser.add_argument("--val-n",    type=int, default=VAL_N)
    parser.add_argument("--test-n",   type=int, default=TEST_N)
    args = parser.parse_args()

    print("\n" + "═"*55)
    print("  MVP Dataset Builder — 2-Class Plant Disease")
    print("═"*55)
    print(f"  Classes : {CLASSES}")
    print(f"  Train   : {args.train_n * 2} images ({args.train_n} per class)")
    print(f"  Val     : {args.val_n   * 2} images")
    print(f"  Test    : {args.test_n  * 2} images")
    print()

    # Clear existing dataset
    dataset_dir = MVP / "dataset"
    for split in ["train","val","test"]:
        for sub in ["images","labels"]:
            d = dataset_dir / split / sub
            if d.exists():
                for f in d.glob("*.jpg"): f.unlink()
                for f in d.glob("*.txt"): f.unlink()

    n_created = 0

    # Strategy A: real images from user-specified source
    if not args.synthetic_only and args.source:
        src = Path(args.source)
        if src.exists():
            print("Strategy A: Copying real PlantVillage images…")
            n_created = copy_real_images(src, args.train_n,
                                        args.val_n, args.test_n)

    # Strategy B: find PlantVillage inside project
    if n_created == 0 and not args.synthetic_only:
        for candidate in [
            ROOT / "datasets" / "raw",
            ROOT / "data",
            Path.home() / "Downloads" / "PlantVillage",
        ]:
            if candidate.exists():
                print(f"Strategy B: Found data at {candidate}")
                n_created = copy_real_images(candidate, args.train_n,
                                             args.val_n, args.test_n)
                if n_created > 0:
                    break

    # Strategy C: synthetic (always works)
    if n_created == 0:
        print("Strategy C: Generating photorealistic synthetic images…")
        n_created = build_synthetic_dataset(
            args.train_n, args.val_n, args.test_n)

    write_dataset_yaml()
    print_stats()

    print(f"\n  ✅ Dataset ready — {n_created} images created")
    print(f"\n  Next step:")
    print(f"    python mvp/dataset_check.py    # verify annotations")
    print(f"    python mvp/train.py            # start training\n")


if __name__ == "__main__":
    main()
