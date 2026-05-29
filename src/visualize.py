"""
visualize.py
─────────────────────────────────────────────────────────────
Visualization utilities for comparing original vs. augmented
images with bounding box overlay.

Outputs
───────
  • Side-by-side comparison grids (original | augmented variants)
  • Bounding box integrity visualisation (before & after)
  • Class colour-coded annotations
  • Saves PNG files for inclusion in research papers/reports
  • Colab compatible: works with matplotlib, no display required

Usage
─────
  # Compare one image with its augmented copies
  python src/visualize.py \
      --image  datasets/train/images/leaf_001.jpg \
      --label  datasets/train/labels/leaf_001.txt \
      --aug-dir data/augmented/images \
      --names  configs/dataset.yaml \
      --output results/viz

  # Compare full folder (random sample)
  python src/visualize.py \
      --folder datasets/train \
      --aug-dir data/augmented \
      --names  configs/dataset.yaml \
      --output results/viz \
      --sample 6

Author  : Your Name
Project : Plant Disease YOLOv8
"""

import argparse
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from loguru import logger

# Matplotlib — non-interactive backend for Colab / headless servers
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ─────────────────────────────────────────────────────────────
# COLOUR PALETTE (BGR for OpenCV, RGB for matplotlib)
# ─────────────────────────────────────────────────────────────

_PALETTE_RGB = [
    (0,  200,   0),   # Healthy       → Green
    (255,  50,  50),  # Bacterial     → Red
    (255, 165,   0),  # Early Blight  → Orange
    ( 50,  50, 255),  # Late Blight   → Blue
    (180,   0, 255),  # Leaf Mold     → Purple
    (255, 255,   0),  # Septoria      → Yellow
    (  0, 200, 200),  # Spider Mites  → Cyan
    (255,  80, 180),  # Target Spot   → Pink
    (120, 255, 120),  # TYLCV         → Lime
    (255, 140,  60),  # Mosaic Virus  → Amber
]

def _get_rgb(cls_id: int) -> Tuple[float, float, float]:
    r, g, b = _PALETTE_RGB[cls_id % len(_PALETTE_RGB)]
    return r / 255, g / 255, b / 255


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def load_yaml_names(yaml_path: str) -> Dict[int, str]:
    """Load class names from dataset.yaml."""
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)
    return cfg.get("names", {})


def read_labels(label_path: Path):
    """Return (class_ids, bboxes) from a YOLO label file."""
    class_ids, bboxes = [], []
    if label_path.exists():
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    class_ids.append(int(parts[0]))
                    bboxes.append(tuple(map(float, parts[1:])))
    return class_ids, bboxes


def yolo_to_xyxy(xc, yc, w, h, W, H):
    """Convert YOLO normalised coords to pixel (x1,y1,x2,y2)."""
    x1 = int((xc - w / 2) * W)
    y1 = int((yc - h / 2) * H)
    x2 = int((xc + w / 2) * W)
    y2 = int((yc + h / 2) * H)
    return max(0, x1), max(0, y1), min(W, x2), min(H, y2)


def draw_boxes_on_image(
    image:       np.ndarray,
    class_ids:   List[int],
    bboxes:      List[Tuple],
    class_names: Dict[int, str],
    thickness:   int = 2,
) -> np.ndarray:
    """
    Draw YOLO bounding boxes on a BGR image using OpenCV.

    Returns:
        Annotated copy of the image (RGB for matplotlib).
    """
    H, W = image.shape[:2]
    ann  = image.copy()

    for cls_id, (xc, yc, bw, bh) in zip(class_ids, bboxes):
        x1, y1, x2, y2 = yolo_to_xyxy(xc, yc, bw, bh, W, H)
        r, g, b = _PALETTE_RGB[cls_id % len(_PALETTE_RGB)]
        colour  = (b, g, r)   # OpenCV uses BGR

        cv2.rectangle(ann, (x1, y1), (x2, y2), colour, thickness)

        label = class_names.get(cls_id, f"cls{cls_id}")
        text  = f"{label}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(ann, (x1, y1 - th - 6), (x1 + tw + 4, y1), colour, -1)
        cv2.putText(ann, text, (x1 + 2, y1 - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    return cv2.cvtColor(ann, cv2.COLOR_BGR2RGB)


# ─────────────────────────────────────────────────────────────
# VISUALISATION FUNCTIONS
# ─────────────────────────────────────────────────────────────

def plot_comparison(
    original_img:  np.ndarray,
    original_lbl:  Tuple,
    aug_imgs:      List[np.ndarray],
    aug_lbls:      List[Tuple],
    class_names:   Dict[int, str],
    title:         str = "Augmentation Comparison",
    save_path:     Optional[Path] = None,
) -> None:
    """
    Plot original image alongside augmented variants in a grid.

    Layout:  [original | aug0 | aug1 | aug2 ...]
             with bounding boxes overlaid on all panels.

    Args:
        original_img : BGR numpy array of original image.
        original_lbl : (class_ids, bboxes) for original.
        aug_imgs     : List of BGR augmented images.
        aug_lbls     : Corresponding labels for each augmented image.
        class_names  : {class_id: name} mapping.
        title        : Figure title.
        save_path    : If given, save figure to this path.
    """
    all_imgs  = [original_img] + aug_imgs
    all_lbls  = [original_lbl] + aug_lbls
    all_titles = ["Original"] + [f"Aug #{i+1}" for i in range(len(aug_imgs))]

    n_cols = min(4, len(all_imgs))
    n_rows = (len(all_imgs) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(5 * n_cols, 5 * n_rows))
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)

    # Flatten axes for uniform indexing
    axes = np.array(axes).flatten() if n_rows * n_cols > 1 else [axes]

    for ax, img, lbl, ttl in zip(axes, all_imgs, all_lbls, all_titles):
        cls_ids, bboxes = lbl
        annotated = draw_boxes_on_image(img, cls_ids, bboxes, class_names)
        ax.imshow(annotated)
        ax.set_title(ttl, fontsize=10)
        ax.axis("off")

    # Hide unused axes
    for ax in axes[len(all_imgs):]:
        ax.set_visible(False)

    # ── Legend ───────────────────────────────────────────────
    unique_ids = set()
    for cls_ids, _ in all_lbls:
        unique_ids.update(cls_ids)
    patches = [
        mpatches.Patch(color=_get_rgb(cid), label=class_names.get(cid, f"cls{cid}"))
        for cid in sorted(unique_ids)
    ]
    if patches:
        fig.legend(handles=patches, loc="lower center", ncol=min(5, len(patches)),
                   bbox_to_anchor=(0.5, -0.02), frameon=False)

    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {save_path}")
    else:
        plt.show()

    plt.close(fig)


def plot_bbox_integrity(
    original_img: np.ndarray,
    original_lbl: Tuple,
    aug_img:      np.ndarray,
    aug_lbl:      Tuple,
    class_names:  Dict[int, str],
    save_path:    Optional[Path] = None,
) -> None:
    """
    Side-by-side bbox integrity check: original vs one augmented image.

    Used to verify that bounding box coordinates are correctly
    transformed alongside the image (rotation, flip, crop).
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle("Bounding Box Integrity Check", fontsize=13, fontweight="bold")

    orig_ann = draw_boxes_on_image(original_img, *original_lbl, class_names)
    aug_ann  = draw_boxes_on_image(aug_img,      *aug_lbl,      class_names)

    ax1.imshow(orig_ann);  ax1.set_title("Original", fontsize=11); ax1.axis("off")
    ax2.imshow(aug_ann);   ax2.set_title("Augmented", fontsize=11); ax2.axis("off")

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
        logger.info(f"Saved: {save_path}")
    else:
        plt.show()
    plt.close(fig)


# ─────────────────────────────────────────────────────────────
# BATCH MODE
# ─────────────────────────────────────────────────────────────

def visualize_folder(
    folder:      str,
    aug_dir:     str,
    names_yaml:  str,
    output_dir:  str,
    n_sample:    int = 6,
) -> None:
    """
    Randomly sample n_sample images and generate comparison grids.
    """
    folder_path  = Path(folder)
    aug_path     = Path(aug_dir)
    out_path     = Path(output_dir)
    class_names  = load_yaml_names(names_yaml)

    img_dir = folder_path / "images"
    lbl_dir = folder_path / "labels"
    aug_img_dir = aug_path / "images"
    aug_lbl_dir = aug_path / "labels"

    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
    all_imgs   = [f for f in img_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS]
    sample     = random.sample(all_imgs, min(n_sample, len(all_imgs)))

    for img_file in sample:
        orig_img = cv2.imread(str(img_file))
        if orig_img is None:
            continue

        orig_lbl = read_labels(lbl_dir / img_file.with_suffix(".txt").name)

        # Find augmented variants
        aug_variants = sorted(aug_img_dir.glob(f"{img_file.stem}_aug*.jpg"))[:4]
        aug_imgs, aug_lbls = [], []
        for av in aug_variants:
            ai = cv2.imread(str(av))
            if ai is not None:
                aug_imgs.append(ai)
                aug_lbls.append(read_labels(aug_lbl_dir / av.with_suffix(".txt").name))

        if not aug_imgs:
            logger.warning(f"No augmented copies found for: {img_file.name}")
            continue

        # Comparison grid
        plot_comparison(
            original_img  = orig_img,
            original_lbl  = orig_lbl,
            aug_imgs      = aug_imgs,
            aug_lbls      = aug_lbls,
            class_names   = class_names,
            title         = f"Augmentation — {img_file.name}",
            save_path     = out_path / f"compare_{img_file.stem}.png",
        )

        # Bbox integrity (first augmented copy)
        plot_bbox_integrity(
            original_img = orig_img,
            original_lbl = orig_lbl,
            aug_img      = aug_imgs[0],
            aug_lbl      = aug_lbls[0],
            class_names  = class_names,
            save_path    = out_path / f"bbox_check_{img_file.stem}.png",
        )

    logger.success(f"Visualizations saved to: {out_path}")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Visualize original vs augmented images with bbox overlay.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--folder",  type=str, required=True,
                   help="Source split folder (with images/ and labels/)")
    p.add_argument("--aug-dir", type=str, required=True,
                   help="Augmented dataset folder")
    p.add_argument("--names",   type=str, default="configs/dataset.yaml",
                   help="Path to dataset.yaml for class names")
    p.add_argument("--output",  type=str, default="results/viz",
                   help="Output folder for saved comparison images")
    p.add_argument("--sample",  type=int, default=6,
                   help="Number of random images to visualize")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    visualize_folder(
        folder     = args.folder,
        aug_dir    = args.aug_dir,
        names_yaml = args.names,
        output_dir = args.output,
        n_sample   = args.sample,
    )
