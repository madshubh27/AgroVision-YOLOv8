"""
preprocess.py
───────────────────────────────────────────────────────────────
Image preprocessing pipeline for YOLOv8 plant disease detection.

Preprocessing steps applied per image:
  1. Decode & validate image integrity
  2. Resize with letterboxing (preserves aspect ratio)
  3. CLAHE (Contrast Limited Adaptive Histogram Equalisation)
     → Improves visibility in low-light / overcast farm conditions
  4. Gaussian denoising (reduce camera/sensor noise)
  5. Normalise to [0, 255] uint8 for OpenCV compatibility
  6. Save to output directory (copies label unchanged)

Why preprocess before training?
  • Consistent input resolution reduces memory surprises
  • CLAHE recovers fine leaf-texture detail lost in shadows
  • Denoising prevents the model from learning noise patterns
  • Letterboxing avoids distortion-induced bbox drift

Usage (local)
─────────────
  python src/preprocess.py \
      --input  datasets/train \
      --output data/processed/train \
      --imgsz  640 \
      --clahe \
      --denoise

Usage (Google Colab)
────────────────────
  !python src/preprocess.py \
      --input  /content/datasets/train \
      --output /content/processed/train \
      --imgsz  640 --clahe --denoise

Author  : Your Name
Project : Plant Disease YOLOv8
"""

import argparse
import shutil
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from loguru import logger
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────

IMAGE_EXTS  = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PAD_COLOUR  = (114, 114, 114)   # YOLOv8 default letterbox grey


# ─────────────────────────────────────────────────────────────
# STEP 1 — LETTERBOX RESIZE
# ─────────────────────────────────────────────────────────────

def letterbox_resize(
    image:       np.ndarray,
    target_size: int = 640,
) -> np.ndarray:
    """
    Resize image to target_size × target_size using letterboxing.

    Letterboxing maintains the original aspect ratio by padding
    the shorter dimension with grey bars.  This avoids bounding
    box coordinate drift caused by non-uniform stretching.

    Args:
        image       : BGR numpy array (H × W × 3).
        target_size : Output square size in pixels.

    Returns:
        Padded, resized BGR image of shape (target_size, target_size, 3).
    """
    h, w  = image.shape[:2]
    scale = min(target_size / w, target_size / h)

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Create a canvas filled with the letterbox colour
    canvas = np.full((target_size, target_size, 3), PAD_COLOUR, dtype=np.uint8)

    # Centre the resized image on the canvas
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    return canvas


# ─────────────────────────────────────────────────────────────
# STEP 2 — CLAHE ENHANCEMENT
# ─────────────────────────────────────────────────────────────

def apply_clahe(
    image:         np.ndarray,
    clip_limit:    float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalisation (CLAHE)
    to the luminance channel of the image.

    Why CLAHE?
      Leaf disease images captured in the field often suffer from
      uneven illumination — bright highlights on sunlit areas and
      deep shadows in the canopy.  CLAHE locally enhances contrast
      without amplifying noise (unlike global histogram equalisation).

    Args:
        image          : BGR uint8 numpy array.
        clip_limit     : Contrast clipping threshold.
        tile_grid_size : Size of the local neighbourhood tiles.

    Returns:
        CLAHE-enhanced BGR image.
    """
    # Work in LAB colour space so only luminance is modified
    lab     = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe_obj = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq      = clahe_obj.apply(l)

    lab_eq    = cv2.merge([l_eq, a, b])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


# ─────────────────────────────────────────────────────────────
# STEP 3 — GAUSSIAN DENOISING
# ─────────────────────────────────────────────────────────────

def denoise_image(
    image:  np.ndarray,
    h:      int = 7,
    h_col:  int = 7,
    template_window_size: int = 7,
    search_window_size:   int = 21,
) -> np.ndarray:
    """
    Apply Non-Local Means denoising to reduce sensor noise.

    Field-captured leaf images frequently exhibit noise from:
      • High-ISO mobile phone cameras
      • JPEG compression artefacts
      • Mist / rain particles on the lens

    Args:
        image                : BGR uint8 numpy array.
        h                    : Filter strength (luminance).
        h_col                : Filter strength (colour).
        template_window_size : Odd size of patch used to compute weights.
        search_window_size   : Odd size of search window.

    Returns:
        Denoised BGR image.
    """
    return cv2.fastNlMeansDenoisingColored(
        image,
        None,
        h,
        h_col,
        template_window_size,
        search_window_size,
    )


# ─────────────────────────────────────────────────────────────
# IMAGE INTEGRITY CHECK
# ─────────────────────────────────────────────────────────────

def is_valid_image(path: Path) -> bool:
    """
    Return True if the file can be decoded as a valid image.

    Corrupt or truncated files return False.
    """
    img = cv2.imread(str(path))
    return img is not None and img.size > 0


# ─────────────────────────────────────────────────────────────
# PIPELINE ORCHESTRATOR
# ─────────────────────────────────────────────────────────────

def preprocess_split(
    input_dir:   str,
    output_dir:  str,
    imgsz:       int  = 640,
    apply_clahe: bool = True,
    apply_denoise: bool = False,
    skip_corrupt: bool = True,
) -> dict:
    """
    Preprocess all images in input_dir/images and copy labels.

    Args:
        input_dir     : Split directory (e.g. datasets/train) with
                        images/ and labels/ subfolders.
        output_dir    : Destination directory (same structure).
        imgsz         : Target square size for letterbox resize.
        apply_clahe   : Apply CLAHE contrast enhancement.
        apply_denoise : Apply NL-Means denoising (slower).
        skip_corrupt  : If True, skip unreadable images; else abort.

    Returns:
        dict with keys 'processed', 'skipped', 'total'.
    """
    in_path  = Path(input_dir)
    out_path = Path(output_dir)

    in_img_dir  = in_path  / "images"
    in_lbl_dir  = in_path  / "labels"
    out_img_dir = out_path / "images"
    out_lbl_dir = out_path / "labels"

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    image_files = [f for f in sorted(in_img_dir.iterdir())
                   if f.suffix.lower() in IMAGE_EXTS]

    logger.info(f"Preprocessing {len(image_files)} images in {input_dir}")
    logger.info(f"  → CLAHE   : {apply_clahe}")
    logger.info(f"  → Denoise : {apply_denoise}")
    logger.info(f"  → Size    : {imgsz}×{imgsz}")

    stats = {"processed": 0, "skipped": 0, "total": len(image_files)}

    for img_file in tqdm(image_files, desc="  Preprocessing", unit="img"):

        # ── Integrity check ───────────────────────────────────
        if not is_valid_image(img_file):
            logger.warning(f"Corrupt / unreadable: {img_file.name}")
            stats["skipped"] += 1
            if not skip_corrupt:
                logger.error("Aborting — set --skip-corrupt to ignore bad files.")
                sys.exit(1)
            continue

        image = cv2.imread(str(img_file))

        # ── Step 1: Letterbox resize ──────────────────────────
        image = letterbox_resize(image, target_size=imgsz)

        # ── Step 2: CLAHE ─────────────────────────────────────
        if apply_clahe:
            image = apply_clahe(image)

        # ── Step 3: Denoising ─────────────────────────────────
        if apply_denoise:
            image = denoise_image(image)

        # ── Save processed image ──────────────────────────────
        out_img_path = out_img_dir / img_file.name
        cv2.imwrite(str(out_img_path), image, [cv2.IMWRITE_JPEG_QUALITY, 95])

        # ── Copy label unchanged (YOLO coords normalised) ─────
        lbl_file = in_lbl_dir / img_file.with_suffix(".txt").name
        if lbl_file.exists():
            shutil.copy2(lbl_file, out_lbl_dir / lbl_file.name)

        stats["processed"] += 1

    logger.success(
        f"Done: {stats['processed']} processed, "
        f"{stats['skipped']} skipped out of {stats['total']}"
    )
    return stats


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess plant disease images for YOLOv8 training.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input",        type=str, required=True,
                        help="Input split directory (contains images/ and labels/)")
    parser.add_argument("--output",       type=str, required=True,
                        help="Output directory for preprocessed data")
    parser.add_argument("--imgsz",        type=int,  default=640,
                        help="Target image size (square)")
    parser.add_argument("--clahe",        action="store_true", default=True,
                        help="Apply CLAHE contrast enhancement")
    parser.add_argument("--no-clahe",     action="store_true",
                        help="Disable CLAHE")
    parser.add_argument("--denoise",      action="store_true",
                        help="Apply Non-Local Means denoising (slow)")
    parser.add_argument("--skip-corrupt", action="store_true", default=True,
                        help="Skip corrupt images instead of aborting")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    preprocess_split(
        input_dir     = args.input,
        output_dir    = args.output,
        imgsz         = args.imgsz,
        apply_clahe   = args.clahe and not args.no_clahe,
        apply_denoise = args.denoise,
        skip_corrupt  = args.skip_corrupt,
    )
