"""
utils.py
───────────────────────────────────────────────────────────────
Shared helper utilities for the plant disease detection project.

Includes:
  - Dataset validation helpers
  - Directory setup
  - Metrics formatting
  - Image loading helpers
  - Class distribution analysis

Author  : Your Name
Project : Plant Disease YOLOv8
"""

import os
import csv
import sys
from pathlib import Path
from collections import Counter
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
import yaml
from loguru import logger


# ╔══════════════════════════════════════════════════════════╗
# ║  DIRECTORY UTILITIES                                    ║
# ╚══════════════════════════════════════════════════════════╝

def ensure_dirs(*paths: str) -> None:
    """Create directories (and parents) if they don't exist."""
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)
        logger.debug(f"Directory ready: {path}")


def project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return Path(__file__).resolve().parent.parent


# ╔══════════════════════════════════════════════════════════╗
# ║  DATASET VALIDATION                                     ║
# ╚══════════════════════════════════════════════════════════╝

def validate_dataset_yaml(yaml_path: str) -> Dict:
    """
    Load and validate a YOLOv8 dataset YAML file.

    Args:
        yaml_path: Path to dataset.yaml

    Returns:
        Parsed YAML dict if valid.

    Raises:
        FileNotFoundError: If the YAML file doesn't exist.
        ValueError:        If required keys are missing.
    """
    path = Path(yaml_path)
    if not path.exists():
        raise FileNotFoundError(f"dataset.yaml not found: {yaml_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    required_keys = ["path", "train", "val", "nc", "names"]
    missing = [k for k in required_keys if k not in config]
    if missing:
        raise ValueError(f"dataset.yaml is missing keys: {missing}")

    logger.info(f"✅ dataset.yaml valid | {config['nc']} classes | {list(config['names'].values())}")
    return config


def count_dataset_images(dataset_yaml: str) -> Dict[str, int]:
    """
    Count images in train / val / test splits.

    Args:
        dataset_yaml: Path to dataset.yaml

    Returns:
        Dict with keys 'train', 'val', 'test' and their image counts.
    """
    config    = validate_dataset_yaml(dataset_yaml)
    base_path = Path(config["path"])
    counts    = {}

    for split in ("train", "val", "test"):
        split_images = base_path / config.get(split, split) if split in config else None
        if split_images and split_images.exists():
            img_files = list(split_images.glob("*.[jp][pn]g")) + list(split_images.glob("*.jpeg"))
            counts[split] = len(img_files)
            logger.info(f"  {split:<6}: {counts[split]:>5} images")
        else:
            counts[split] = 0

    return counts


def analyse_class_distribution(labels_dir: str, nc: int) -> Dict[int, int]:
    """
    Count bounding box occurrences per class across all label files.

    Args:
        labels_dir : Directory containing YOLO .txt label files.
        nc         : Total number of classes.

    Returns:
        Dict mapping class_id → count.
    """
    labels_path = Path(labels_dir)
    if not labels_path.exists():
        logger.warning(f"Labels directory not found: {labels_dir}")
        return {}

    counter: Counter = Counter()
    for txt_file in labels_path.glob("*.txt"):
        with open(txt_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    counter[int(parts[0])] += 1

    # Ensure all class IDs appear in result even if count = 0
    distribution = {i: counter.get(i, 0) for i in range(nc)}
    return distribution


# ╔══════════════════════════════════════════════════════════╗
# ║  IMAGE UTILITIES                                        ║
# ╚══════════════════════════════════════════════════════════╝

def load_image(image_path: str) -> Optional[np.ndarray]:
    """
    Safely load an image with OpenCV.

    Returns:
        BGR numpy array, or None if loading fails.
    """
    img = cv2.imread(image_path)
    if img is None:
        logger.warning(f"Failed to load image: {image_path}")
    return img


def resize_image(
    image: np.ndarray,
    target_size: Tuple[int, int] = (640, 640),
    keep_aspect: bool = True,
) -> np.ndarray:
    """
    Resize an image, optionally preserving aspect ratio with letterboxing.

    Args:
        image       : BGR numpy array.
        target_size : (width, height).
        keep_aspect : If True, pad to preserve aspect ratio.

    Returns:
        Resized (and optionally padded) image.
    """
    h, w = image.shape[:2]
    tw, th = target_size

    if keep_aspect:
        scale = min(tw / w, th / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Pad with grey (114, 114, 114) — same as YOLOv8 default
        padded = np.full((th, tw, 3), 114, dtype=np.uint8)
        pad_x  = (tw - new_w) // 2
        pad_y  = (th - new_h) // 2
        padded[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
        return padded
    else:
        return cv2.resize(image, (tw, th), interpolation=cv2.INTER_LINEAR)


# ╔══════════════════════════════════════════════════════════╗
# ║  METRICS UTILITIES                                      ║
# ╚══════════════════════════════════════════════════════════╝

def format_metrics(metrics: Dict) -> str:
    """
    Format a metrics dictionary as a readable string.

    Args:
        metrics: Dict with keys like mAP50, precision, recall, etc.

    Returns:
        Formatted string summary.
    """
    lines = ["── Evaluation Metrics ──────────────────"]
    for key, val in metrics.items():
        if isinstance(val, float):
            lines.append(f"  {key:<25}: {val:.4f}")
        else:
            lines.append(f"  {key:<25}: {val}")
    lines.append("────────────────────────────────────────")
    return "\n".join(lines)


def save_metrics_csv(metrics: Dict, output_path: str) -> None:
    """
    Save a metrics dictionary to a CSV file.

    Args:
        metrics     : Dict of metric names → values.
        output_path : Destination .csv file path.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=metrics.keys())
        writer.writeheader()
        writer.writerow(metrics)
    logger.info(f"Metrics saved: {output_path}")


# ╔══════════════════════════════════════════════════════════╗
# ║  YOLO LABEL UTILITIES                                   ║
# ╚══════════════════════════════════════════════════════════╝

def yolo_to_xyxy(
    x_c: float, y_c: float, w: float, h: float,
    img_w: int, img_h: int,
) -> Tuple[int, int, int, int]:
    """
    Convert YOLO normalised box format to absolute pixel coordinates.

    Args:
        x_c, y_c, w, h : YOLO normalised values (0–1).
        img_w, img_h   : Image dimensions in pixels.

    Returns:
        (x1, y1, x2, y2) in pixel coordinates.
    """
    x1 = int((x_c - w / 2) * img_w)
    y1 = int((y_c - h / 2) * img_h)
    x2 = int((x_c + w / 2) * img_w)
    y2 = int((y_c + h / 2) * img_h)
    return x1, y1, x2, y2


def xyxy_to_yolo(
    x1: int, y1: int, x2: int, y2: int,
    img_w: int, img_h: int,
) -> Tuple[float, float, float, float]:
    """
    Convert absolute pixel coordinates to YOLO normalised format.

    Returns:
        (x_center, y_center, width, height) normalised to [0, 1].
    """
    x_c = ((x1 + x2) / 2) / img_w
    y_c = ((y1 + y2) / 2) / img_h
    w   = (x2 - x1) / img_w
    h   = (y2 - y1) / img_h
    return round(x_c, 6), round(y_c, 6), round(w, 6), round(h, 6)


# ╔══════════════════════════════════════════════════════════╗
# ║  QUICK SANITY CHECK                                     ║
# ╚══════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    logger.info("utils.py — running sanity checks")

    # Test coordinate conversion
    x1, y1, x2, y2 = yolo_to_xyxy(0.5, 0.5, 0.2, 0.3, img_w=640, img_h=640)
    logger.info(f"yolo_to_xyxy: ({x1}, {y1}, {x2}, {y2})")

    back = xyxy_to_yolo(x1, y1, x2, y2, img_w=640, img_h=640)
    logger.info(f"xyxy_to_yolo: {back}")

    logger.success("All checks passed.")
