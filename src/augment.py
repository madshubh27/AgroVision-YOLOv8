"""
augment.py
─────────────────────────────────────────────────────────────
Research-grade augmentation pipeline for plant disease detection.

8 Augmentation Categories:
  1. Gaussian Blur     — wind / camera shake
  2. Motion Blur       — drone / panning
  3. Shadow            — canopy / cloud cast shadows
  4. Brightness        — diurnal lighting variation
  5. Rotation          — camera tilt / terrain slope
  6. Gaussian Noise    — sensor / ISO noise
  7. Contrast (CLAHE)  — overcast / low-contrast conditions
  8. Occlusion         — leaf overlap / netting / mud

Bounding boxes are transformed in sync (Albumentations bbox_params).
Falls back to OpenCV-only photometric augmentations if albumentations
is unavailable (bboxes unchanged in fallback mode).

Usage
─────
  python src/augment.py \
      --input   datasets/train \
      --output  data/augmented \
      --level   medium \
      --copies  4

  # Google Colab
  !python src/augment.py \
      --input  /content/datasets/train \
      --output /content/augmented \
      --level  heavy --copies 5

Author  : Your Name
Project : Plant Disease YOLOv8
"""

import argparse
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from loguru import logger
from tqdm import tqdm

try:
    import albumentations as A
    _ALBU = True
except ImportError:
    _ALBU = False
    logger.warning("albumentations not found — OpenCV-only fallback active.")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ════════════════════════════════════════════════════════════
# PIPELINE BUILDER
# ════════════════════════════════════════════════════════════

def build_pipeline(level: str) -> "A.Compose":
    """
    Return a bbox-aware Albumentations Compose pipeline.

    Research rationale for each transform is documented in
    docs/AUGMENTATION_STRATEGY.md.

    Args:
        level: 'light' | 'medium' | 'heavy'
    """
    assert _ALBU, "albumentations required"

    p_lo  = dict(light=0.25, medium=0.40, heavy=0.55)[level]
    p_mid = dict(light=0.35, medium=0.50, heavy=0.65)[level]
    p_hi  = dict(light=0.45, medium=0.60, heavy=0.75)[level]

    # ─── 1. Gaussian Blur ────────────────────────────────────
    aug_blur = A.GaussianBlur(
        blur_limit=(3, dict(light=7, medium=11, heavy=21)[level]),
        p=p_lo,
    )

    # ─── 2. Motion Blur ──────────────────────────────────────
    aug_motion = A.MotionBlur(
        blur_limit=(5, dict(light=11, medium=17, heavy=25)[level]),
        p=dict(light=0.10, medium=0.30, heavy=0.50)[level],
    )

    # ─── 3. Shadow ───────────────────────────────────────────
    aug_shadow = A.RandomShadow(
        shadow_roi=(0, 0.5, 1, 1),
        num_shadows_lower=1,
        num_shadows_upper=dict(light=1, medium=2, heavy=3)[level],
        shadow_dimension=5,
        p=dict(light=0.20, medium=0.35, heavy=0.50)[level],
    )

    # ─── 4. Brightness Variation ─────────────────────────────
    aug_bright = A.RandomBrightnessContrast(
        brightness_limit=dict(light=0.15, medium=0.35, heavy=0.55)[level],
        contrast_limit  =dict(light=0.15, medium=0.35, heavy=0.55)[level],
        p=p_mid,
    )

    # ─── 5. Rotation + Geometric ─────────────────────────────
    aug_rotate = A.ShiftScaleRotate(
        shift_limit =dict(light=0.05, medium=0.10, heavy=0.15)[level],
        scale_limit =dict(light=0.05, medium=0.15, heavy=0.25)[level],
        rotate_limit=dict(light=10,   medium=20,   heavy=45  )[level],
        border_mode =cv2.BORDER_REFLECT_101,
        p=p_mid,
    )

    # ─── 6. Gaussian Noise ───────────────────────────────────
    aug_noise = A.GaussNoise(
        var_limit=dict(
            light =(10.0,  30.0),
            medium=(20.0,  60.0),
            heavy =(40.0, 100.0),
        )[level],
        p=p_lo,
    )

    # ─── 7. Contrast / CLAHE ─────────────────────────────────
    aug_clahe = A.CLAHE(
        clip_limit    =dict(light=2.0, medium=3.0, heavy=4.0)[level],
        tile_grid_size=(8, 8),
        p=p_lo,
    )

    # ─── 8. Occlusion ────────────────────────────────────────
    aug_occ = A.CoarseDropout(
        max_holes  =dict(light=4,  medium=8,  heavy=12)[level],
        max_height =dict(light=20, medium=40, heavy=64)[level],
        max_width  =dict(light=20, medium=40, heavy=64)[level],
        min_holes  =1,
        fill_value =114,
        p=dict(light=0.15, medium=0.30, heavy=0.45)[level],
    )

    # ─── Geometric flips ─────────────────────────────────────
    flips = [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.15)]

    # ─── Weather (medium + heavy) ────────────────────────────
    weather = []
    if level in ("medium", "heavy"):
        weather += [
            A.RandomFog(
                fog_coef_lower=0.10,
                fog_coef_upper=0.30 if level == "medium" else 0.50,
                alpha_coef=0.08, p=0.20,
            ),
            A.HueSaturationValue(
                hue_shift_limit =10 if level == "medium" else 25,
                sat_shift_limit =20 if level == "medium" else 40,
                val_shift_limit =10 if level == "medium" else 25,
                p=0.40,
            ),
        ]
    if level == "heavy":
        weather += [
            A.RandomRain(
                slant_lower=-10, slant_upper=10,
                drop_length=15, drop_width=1,
                brightness_coefficient=0.9, p=0.20,
            ),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=0.25),
        ]

    return A.Compose(
        flips + [aug_blur, aug_motion, aug_shadow, aug_bright,
                 aug_rotate, aug_noise, aug_clahe, aug_occ] + weather,
        bbox_params=A.BboxParams(
            format        ="yolo",
            label_fields  =["class_labels"],
            min_visibility=0.25,
        ),
    )


# ════════════════════════════════════════════════════════════
# OPENCV FALLBACK
# ════════════════════════════════════════════════════════════

def opencv_augment(image: np.ndarray) -> np.ndarray:
    """
    Photometric-only augmentation when albumentations is absent.
    Bounding boxes are NOT modified — only photometric changes applied.
    """
    def _blur(i):
        k = random.choice([3, 5, 7])
        return cv2.GaussianBlur(i, (k, k), 0)

    def _motion(i):
        d = random.randint(8, 14)
        k = np.zeros((d, d)); k[d // 2, :] = 1.0 / d
        return cv2.filter2D(i, -1, k)

    def _bright(i):
        hsv = cv2.cvtColor(i, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.6, 1.5), 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    def _noise(i):
        n = np.random.normal(0, random.uniform(10, 40), i.shape).astype(np.float32)
        return np.clip(i.astype(np.float32) + n, 0, 255).astype(np.uint8)

    def _clahe(i):
        lab = cv2.cvtColor(i, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        return cv2.cvtColor(cv2.merge([cl, a, b]), cv2.COLOR_LAB2BGR)

    def _occ(i):
        h, w = i.shape[:2]
        out  = i.copy()
        for _ in range(random.randint(2, 5)):
            ph = random.randint(15, 50)
            pw = random.randint(15, 50)
            py = random.randint(0, max(0, h - ph))
            px = random.randint(0, max(0, w - pw))
            out[py:py+ph, px:px+pw] = 114
        return out

    ops    = [_blur, _motion, _bright, _noise, _clahe, _occ]
    chosen = random.sample(ops, k=random.randint(3, 5))
    for op in chosen:
        image = op(image)
    return image


# ════════════════════════════════════════════════════════════
# LABEL I/O
# ════════════════════════════════════════════════════════════

def read_labels(path: Path):
    cls_ids, bboxes = [], []
    if path.exists():
        for line in path.read_text().splitlines():
            p = line.strip().split()
            if len(p) == 5:
                cls_ids.append(int(p[0]))
                bboxes.append(tuple(map(float, p[1:])))
    return cls_ids, bboxes


def write_labels(path: Path, cls_ids: List[int], bboxes: List[Tuple]) -> None:
    lines = [f"{c} " + " ".join(f"{v:.6f}" for v in b)
             for c, b in zip(cls_ids, bboxes)]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


# ════════════════════════════════════════════════════════════
# RUNNER
# ════════════════════════════════════════════════════════════

def augment_dataset(
    input_dir:  str,
    output_dir: str,
    level:      str = "medium",
    num_copies: int = 4,
) -> Dict:
    """
    Generate num_copies augmented variants per image in input_dir.

    Args:
        input_dir  : Split folder (images/ + labels/ subfolders).
        output_dir : Destination folder (same structure).
        level      : 'light' | 'medium' | 'heavy'.
        num_copies : Augmented copies per source image.

    Returns:
        Stats dict.
    """
    in_path  = Path(input_dir)
    out_path = Path(output_dir)

    in_img  = in_path  / "images";  in_lbl  = in_path  / "labels"
    out_img = out_path / "images";  out_lbl = out_path / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    if not in_img.exists():
        logger.error(f"images/ dir not found: {in_img}")
        sys.exit(1)

    imgs = [f for f in sorted(in_img.iterdir()) if f.suffix.lower() in IMAGE_EXTS]
    if not imgs:
        logger.warning("No images found.")
        return {"total": 0, "generated": 0, "skipped": 0}

    pipeline = build_pipeline(level) if _ALBU else None
    backend  = "Albumentations" if _ALBU else "OpenCV"

    logger.info("=" * 55)
    logger.info("  Plant Disease Augmentation Pipeline")
    logger.info("=" * 55)
    logger.info(f"  Backend   : {backend}")
    logger.info(f"  Level     : {level}")
    logger.info(f"  Source    : {len(imgs)} images")
    logger.info(f"  Copies    : {num_copies} → {len(imgs) * num_copies} augmented")
    logger.info("=" * 55)

    stats = {"total": len(imgs), "generated": 0, "skipped": 0}

    for img_file in tqdm(imgs, desc="Augmenting", unit="img"):
        image = cv2.imread(str(img_file))
        if image is None:
            logger.warning(f"Cannot read: {img_file.name}")
            stats["skipped"] += 1
            continue

        cls_ids, bboxes = read_labels(in_lbl / img_file.with_suffix(".txt").name)

        for idx in range(num_copies):
            stem    = f"{img_file.stem}_aug{idx:02d}"
            out_i   = out_img / f"{stem}.jpg"
            out_l   = out_lbl / f"{stem}.txt"

            if pipeline is not None:
                try:
                    res     = pipeline(image=image, bboxes=bboxes, class_labels=cls_ids)
                    aug_img = res["image"]
                    aug_bb  = res["bboxes"]
                    aug_cls = res["class_labels"]
                except Exception as e:
                    logger.debug(f"Albumentations error ({img_file.name}): {e}")
                    aug_img = opencv_augment(image)
                    aug_bb, aug_cls = bboxes, cls_ids
            else:
                aug_img = opencv_augment(image)
                aug_bb, aug_cls = bboxes, cls_ids

            cv2.imwrite(str(out_i), aug_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            write_labels(out_l, aug_cls, aug_bb)
            stats["generated"] += 1

    logger.success(
        f"Done — {stats['generated']} generated, "
        f"{stats['skipped']} skipped."
    )
    return stats


# ════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="8-strategy augmentation pipeline for YOLOv8 plant disease detection.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input",   required=True,  help="Input split dir (images/ + labels/)")
    p.add_argument("--output",  required=True,  help="Output dir for augmented data")
    p.add_argument("--level",   default="medium", choices=["light", "medium", "heavy"])
    p.add_argument("--copies",  type=int, default=4, help="Augmented copies per image")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    augment_dataset(args.input, args.output, args.level, args.copies)
