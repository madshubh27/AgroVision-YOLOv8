"""
visualize_labels.py
═══════════════════════════════════════════════════════════════
Draw bounding boxes on images and display / save side-by-side
so you can visually verify annotations are correct.

This is the FASTEST way to spot wrong class IDs, misaligned
boxes, or annotation format errors.

Usage
─────
  python debug/visualize_labels.py                   # 9 random train images
  python debug/visualize_labels.py --n 16 --split val
  python debug/visualize_labels.py --image path/to/img.jpg
  python debug/visualize_labels.py --save            # Save grid to debug/
  python debug/visualize_labels.py --class-filter 3  # Only show class 3
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT   = Path(__file__).resolve().parent.parent
DBG    = ROOT / "debug"
sys.path.insert(0, str(ROOT / "src"))

# 20 distinct colours for 20 classes
PALETTE = [
    (255,56,56),(255,157,151),(255,112,31),(255,178,29),(207,210,49),
    (72,249,10),(146,204,23),(61,219,134),(26,147,52),(0,212,187),
    (44,153,168),(0,194,255),(52,69,147),(100,115,255),(0,24,236),
    (132,56,255),(82,0,133),(203,56,255),(255,149,200),(255,55,199),
]


def load_cfg(yaml_path: str):
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)
    base  = Path(cfg.get("path", ROOT))
    if not base.is_absolute():
        base = ROOT / base
    nc    = int(cfg.get("nc", 1))
    names = cfg.get("names", [f"class_{i}" for i in range(nc)])
    return cfg, base, nc, names


def get_split_dirs(cfg: dict, base: Path, split: str):
    rel = cfg.get(split)
    if rel is None:
        return None, None
    img_dir = base / rel / "images" if not rel.endswith("images") else base/rel
    lbl_dir = Path(str(img_dir).replace("images","labels"))
    return img_dir, lbl_dir


def draw_boxes(img: np.ndarray, label_path: Path, names: list,
               class_filter: int = None) -> np.ndarray:
    """Draw YOLO boxes on image. Returns annotated copy."""
    canvas = img.copy()
    h, w   = img.shape[:2]

    if not label_path.exists():
        cv2.putText(canvas, "NO LABEL FILE", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
        return canvas

    lines = label_path.read_text().strip().splitlines()
    n_drawn = 0

    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls = int(parts[0])
            xc  = float(parts[1])
            yc  = float(parts[2])
            bw  = float(parts[3])
            bh  = float(parts[4])
        except ValueError:
            continue

        if class_filter is not None and cls != class_filter:
            continue

        # Convert normalised → pixel
        x1 = int((xc - bw/2) * w)
        y1 = int((yc - bh/2) * h)
        x2 = int((xc + bw/2) * w)
        y2 = int((yc + bh/2) * h)

        # Clip
        x1, y1 = max(0,x1), max(0,y1)
        x2, y2 = min(w,x2), min(h,y2)

        colour = PALETTE[cls % len(PALETTE)]
        cv2.rectangle(canvas, (x1,y1), (x2,y2), colour, 2)

        name  = names[cls] if cls < len(names) else f"cls{cls}"
        label = f"[{cls}] {name}"
        (tw,th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        bg_y1 = max(0, y1-th-8)
        cv2.rectangle(canvas, (x1, bg_y1), (x1+tw+6, y1), colour, -1)
        cv2.putText(canvas, label, (x1+3, y1-3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1, cv2.LINE_AA)
        n_drawn += 1

    if n_drawn == 0:
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0,0), (w,30), (0,0,0), -1)
        cv2.addWeighted(overlay, 0.6, canvas, 0.4, 0, canvas)
        cv2.putText(canvas, "NO BOXES (empty label or class filtered)",
                    (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,200,255), 1)

    return canvas


def make_grid(annotated_imgs: list, titles: list,
              cols: int = 3, cell_w: int = 400) -> np.ndarray:
    """Stack annotated images into a labelled grid."""
    rows = (len(annotated_imgs) + cols - 1) // cols
    cell_h = int(cell_w * 0.75)
    grid_h = rows * (cell_h + 30)
    grid_w = cols * cell_w
    grid   = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)

    for idx, (img, title) in enumerate(zip(annotated_imgs, titles)):
        row = idx // cols
        col = idx %  cols
        resized = cv2.resize(img, (cell_w, cell_h))

        y0 = row * (cell_h + 30)
        y1 = y0 + cell_h
        x0 = col * cell_w
        x1 = x0 + cell_w

        grid[y0:y1, x0:x1] = resized

        # Title bar
        cv2.rectangle(grid, (x0, y1), (x1, y1+30), (30,30,30), -1)
        short = title[:40] + "…" if len(title)>40 else title
        cv2.putText(grid, short, (x0+4, y1+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220,220,220), 1, cv2.LINE_AA)

    return grid


def visualize_single(img_path: Path, lbl_dir: Path, names: list,
                     class_filter=None) -> np.ndarray:
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"Cannot read: {img_path}")
        return np.zeros((300, 400, 3), dtype=np.uint8)
    lbl = lbl_dir / (img_path.stem + ".txt")
    return draw_boxes(img, lbl, names, class_filter)


def main():
    parser = argparse.ArgumentParser(
        description="Visualize YOLO bounding box annotations.")
    parser.add_argument("--data",         default=str(ROOT/"configs"/"dataset.yaml"))
    parser.add_argument("--split",        default="train")
    parser.add_argument("--n",            type=int, default=9)
    parser.add_argument("--image",        default=None, help="Single image path")
    parser.add_argument("--save",         action="store_true")
    parser.add_argument("--class-filter", type=int, default=None,
                        help="Only show boxes of this class ID")
    parser.add_argument("--no-display",   action="store_true",
                        help="Don't open a window (headless / Colab)")
    args = parser.parse_args()

    cfg, base, nc, names = load_cfg(args.data)
    print(f"nc={nc}, names={names}")

    # Single image mode
    if args.image:
        img_path = Path(args.image)
        lbl_dir  = img_path.parent.parent / "labels"
        ann      = visualize_single(img_path, lbl_dir, names, args.class_filter)
        title    = img_path.name
        if args.save:
            out = DBG / f"viz_{img_path.stem}.jpg"
            cv2.imwrite(str(out), ann)
            print(f"Saved → {out}")
        if not args.no_display:
            cv2.imshow(title, ann)
            print("Press any key to close")
            cv2.waitKey(0); cv2.destroyAllWindows()
        return

    # Multi-image grid mode
    img_dir, lbl_dir = get_split_dirs(cfg, base, args.split)
    if img_dir is None or not img_dir.exists():
        print(f"Images directory not found for split '{args.split}'")
        sys.exit(1)

    IMG_EXT = {".jpg",".jpeg",".png",".bmp",".webp"}
    all_imgs = sorted([f for f in img_dir.iterdir()
                       if f.suffix.lower() in IMG_EXT])
    if not all_imgs:
        print(f"No images found in {img_dir}")
        sys.exit(1)

    sample = random.sample(all_imgs, min(args.n, len(all_imgs)))
    print(f"Visualizing {len(sample)} images from {args.split}…\n")

    ann_imgs = []
    titles   = []
    for img_path in sample:
        lbl = lbl_dir / (img_path.stem + ".txt")
        lines = []
        if lbl.exists():
            lines = [l for l in lbl.read_text().strip().splitlines() if l.strip()]
        cls_str = ", ".join(
            set(l.split()[0] for l in lines if l.split())
        ) if lines else "NO BOXES"
        titles.append(f"{img_path.name}  [cls: {cls_str}]")

        ann = visualize_single(img_path, lbl_dir, names, args.class_filter)
        ann_imgs.append(ann)
        print(f"  {img_path.name:40s}  boxes={len(lines)}  classes={cls_str}")

    grid = make_grid(ann_imgs, titles, cols=3)

    if args.save or args.no_display:
        out = DBG / f"label_visualization_{args.split}.jpg"
        cv2.imwrite(str(out), grid)
        print(f"\n{GRN if False else ''}Grid saved → {out}")

    if not args.no_display:
        win = f"Label Visualization — {args.split} (press any key to close)"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, min(1400, grid.shape[1]), min(900, grid.shape[0]))
        cv2.imshow(win, grid)
        print("\nPress any key in the image window to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


GRN = "\033[92m"
if __name__ == "__main__":
    main()
