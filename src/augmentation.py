"""
augmentation.py
───────────────────────────────────────────────────────────────
Custom augmentation pipeline for simulating real-world
agricultural conditions in plant disease detection.

Conditions simulated:
  - Motion / wind blur
  - Variable lighting (over/under exposure)
  - CLAHE (low-light enhancement)
  - Fog and rain effects
  - Colour jitter (growth stage variation)
  - Geometric transforms (flip, rotate, crop)

Usage:
    python src/augmentation.py \
        --input  datasets/train/images \
        --output data/augmented \
        --augment-level medium \
        --num-copies 3

Author  : Your Name
Project : Plant Disease YOLOv8
"""

import os
import cv2
import argparse
import random
import numpy as np
from pathlib import Path
from tqdm import tqdm
from loguru import logger

# ── Try importing Albumentations (preferred) ─────────────────
try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2   # noqa: F401 (for optional tensor output)
    ALBUMENTATIONS_AVAILABLE = True
except ImportError:
    ALBUMENTATIONS_AVAILABLE = False
    logger.warning("albumentations not found. Falling back to OpenCV-only augmentations.")


# ╔══════════════════════════════════════════════════════════╗
# ║  AUGMENTATION PRESETS                                    ║
# ╚══════════════════════════════════════════════════════════╝

def build_albumentations_pipeline(level: str = "medium") -> "A.Compose":
    """
    Build an Albumentations augmentation pipeline.

    Args:
        level (str): Augmentation intensity — 'light', 'medium', or 'heavy'.

    Returns:
        A.Compose: The composed augmentation pipeline.
    """
    if not ALBUMENTATIONS_AVAILABLE:
        raise ImportError("albumentations is required. Run: pip install albumentations")

    # ── Shared transforms across all levels ──────────────────
    common = [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.RandomRotate90(p=0.3),
    ]

    # ── Level-specific additions ──────────────────────────────
    if level == "light":
        extra = [
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.4),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        ]

    elif level == "medium":
        extra = [
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
            A.GaussianBlur(blur_limit=(3, 7), p=0.4),
            A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=25, val_shift_limit=15, p=0.5),
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.3),
            A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.3, p=0.2),
            A.RandomRain(slant_lower=-10, slant_upper=10, drop_length=15, p=0.15),
        ]

    elif level == "heavy":
        extra = [
            A.RandomBrightnessContrast(brightness_limit=0.5, contrast_limit=0.5, p=0.6),
            A.GaussianBlur(blur_limit=(5, 11), p=0.5),
            A.MotionBlur(blur_limit=(5, 15), p=0.4),
            A.HueSaturationValue(hue_shift_limit=30, sat_shift_limit=40, val_shift_limit=30, p=0.6),
            A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.4),
            A.RandomFog(fog_coef_lower=0.2, fog_coef_upper=0.5, p=0.3),
            A.RandomRain(slant_lower=-15, slant_upper=15, drop_length=20, p=0.25),
            A.RandomShadow(num_shadows_lower=1, num_shadows_upper=2, p=0.3),
            A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.3),
        ]
    else:
        raise ValueError(f"Unknown augmentation level '{level}'. Choose: light, medium, heavy")

    return A.Compose(common + extra, bbox_params=A.BboxParams(
        format="yolo",
        label_fields=["class_labels"],
        min_visibility=0.3,     # Drop boxes that are < 30% visible after crop
    ))


# ╔══════════════════════════════════════════════════════════╗
# ║  OPENCV FALLBACK AUGMENTATIONS                          ║
# ╚══════════════════════════════════════════════════════════╝

def opencv_gaussian_blur(image: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Apply Gaussian blur to simulate wind/motion blur."""
    ksize = ksize if ksize % 2 == 1 else ksize + 1   # kernel must be odd
    return cv2.GaussianBlur(image, (ksize, ksize), 0)


def opencv_adjust_brightness(image: np.ndarray, factor: float = 1.3) -> np.ndarray:
    """Adjust image brightness by a multiplicative factor."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def opencv_clahe(image: np.ndarray) -> np.ndarray:
    """Apply CLAHE to enhance visibility in low-light / overcast conditions."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_channel = clahe.apply(l_channel)
    return cv2.cvtColor(cv2.merge([l_channel, a, b]), cv2.COLOR_LAB2BGR)


def opencv_add_fog(image: np.ndarray, intensity: float = 0.4) -> np.ndarray:
    """Overlay a white fog layer on the image."""
    fog_layer = np.full_like(image, 255, dtype=np.uint8)
    return cv2.addWeighted(image, 1 - intensity, fog_layer, intensity, 0)


def opencv_horizontal_flip(image: np.ndarray) -> np.ndarray:
    """Flip image horizontally."""
    return cv2.flip(image, 1)


def apply_opencv_augmentations(image: np.ndarray) -> np.ndarray:
    """
    Apply a random selection of OpenCV augmentations.
    Used as fallback when albumentations is unavailable.
    """
    augmentors = [
        lambda img: opencv_gaussian_blur(img, ksize=random.choice([3, 5, 7])),
        lambda img: opencv_adjust_brightness(img, factor=random.uniform(0.7, 1.5)),
        lambda img: opencv_clahe(img),
        lambda img: opencv_add_fog(img, intensity=random.uniform(0.1, 0.35)),
        lambda img: opencv_horizontal_flip(img),
    ]
    # Apply 2–4 random augmentations
    chosen = random.sample(augmentors, k=random.randint(2, 4))
    for aug in chosen:
        image = aug(image)
    return image


# ╔══════════════════════════════════════════════════════════╗
# ║  LABEL HELPERS                                          ║
# ╚══════════════════════════════════════════════════════════╝

def read_yolo_labels(label_path: Path):
    """
    Read a YOLO format label file.

    Returns:
        list[tuple]: Each tuple is (class_id, x_c, y_c, w, h)
    """
    labels = []
    if label_path.exists():
        with open(label_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    cls = int(parts[0])
                    box = tuple(map(float, parts[1:]))
                    labels.append((cls, *box))
    return labels


def write_yolo_labels(label_path: Path, labels: list) -> None:
    """Write YOLO format labels back to a text file."""
    with open(label_path, "w") as f:
        for label in labels:
            cls_id = int(label[0])
            coords = " ".join(f"{v:.6f}" for v in label[1:])
            f.write(f"{cls_id} {coords}\n")


# ╔══════════════════════════════════════════════════════════╗
# ║  MAIN AUGMENTATION RUNNER                               ║
# ╚══════════════════════════════════════════════════════════╝

def augment_dataset(
    input_dir: str,
    output_dir: str,
    augment_level: str = "medium",
    num_copies: int = 3,
    image_extensions: tuple = (".jpg", ".jpeg", ".png", ".bmp"),
) -> None:
    """
    Augment all images in input_dir and save results to output_dir.

    Args:
        input_dir     : Path to input images folder.
        output_dir    : Path to save augmented images and labels.
        augment_level : Augmentation intensity ('light', 'medium', 'heavy').
        num_copies    : Number of augmented copies to generate per image.
        image_extensions : Supported image file extensions.
    """
    input_path  = Path(input_dir)
    output_path = Path(output_dir)
    out_img_dir = output_path / "images"
    out_lbl_dir = output_path / "labels"

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    image_files = [f for f in input_path.iterdir() if f.suffix.lower() in image_extensions]

    if not image_files:
        logger.warning(f"No images found in {input_dir}")
        return

    logger.info(f"Found {len(image_files)} images. Generating {num_copies} augmented copies each.")

    # Build pipeline
    if ALBUMENTATIONS_AVAILABLE:
        pipeline = build_albumentations_pipeline(augment_level)
        logger.info(f"Using Albumentations pipeline (level={augment_level})")
    else:
        pipeline = None
        logger.info("Using OpenCV-only fallback pipeline")

    for img_file in tqdm(image_files, desc="Augmenting images"):
        image = cv2.imread(str(img_file))
        if image is None:
            logger.warning(f"Could not read image: {img_file.name}")
            continue

        # Corresponding label file
        label_file = img_file.parent.parent / "labels" / img_file.with_suffix(".txt").name
        labels = read_yolo_labels(label_file)

        for copy_idx in range(num_copies):
            out_stem = f"{img_file.stem}_aug{copy_idx:02d}"

            if pipeline is not None and labels:
                # Use Albumentations with bounding-box-aware transforms
                bboxes      = [lbl[1:] for lbl in labels]
                class_ids   = [lbl[0] for lbl in labels]

                try:
                    result      = pipeline(image=image, bboxes=bboxes, class_labels=class_ids)
                    aug_image   = result["image"]
                    aug_bboxes  = result["bboxes"]
                    aug_classes = result["class_labels"]
                    aug_labels  = [(c, *b) for c, b in zip(aug_classes, aug_bboxes)]
                except Exception as e:
                    logger.debug(f"Albumentations error for {img_file.name}: {e}. Using OpenCV fallback.")
                    aug_image  = apply_opencv_augmentations(image)
                    aug_labels = labels
            else:
                # OpenCV fallback (does NOT modify bounding boxes)
                aug_image  = apply_opencv_augmentations(image)
                aug_labels = labels

            # ── Save augmented image ──────────────────────────
            out_img_path = out_img_dir / f"{out_stem}.jpg"
            cv2.imwrite(str(out_img_path), aug_image)

            # ── Save corresponding labels ─────────────────────
            out_lbl_path = out_lbl_dir / f"{out_stem}.txt"
            write_yolo_labels(out_lbl_path, aug_labels)

    logger.success(f"Augmentation complete. Results saved to: {output_dir}")


# ╔══════════════════════════════════════════════════════════╗
# ║  CLI ENTRY POINT                                        ║
# ╚══════════════════════════════════════════════════════════╝

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply augmentations to plant disease images for YOLOv8 training.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input",          type=str, required=True,        help="Path to input images directory")
    parser.add_argument("--output",         type=str, required=True,        help="Path to save augmented output")
    parser.add_argument("--augment-level",  type=str, default="medium",     help="Augmentation intensity: light | medium | heavy")
    parser.add_argument("--num-copies",     type=int, default=3,            help="Number of augmented copies per image")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    augment_dataset(
        input_dir     = args.input,
        output_dir    = args.output,
        augment_level = args.augment_level,
        num_copies    = args.num_copies,
    )
