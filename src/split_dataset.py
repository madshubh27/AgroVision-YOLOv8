"""
split_dataset.py
───────────────────────────────────────────────────────────────
Splits a raw labelled image dataset into train / val / test
sets following the YOLO folder convention.

Workflow
────────
  raw_dir/
    images/  ← all source images
    labels/  ← corresponding YOLO .txt annotations

  ──► datasets/
        train/images  + train/labels
        val/images    + val/labels
        test/images   + test/labels

Features
────────
  ✔ Configurable split ratios (default 70 / 20 / 10)
  ✔ Reproducible shuffle via random seed
  ✔ Skips images with no matching label file
  ✔ Generates a split_report.csv summary
  ✔ Google Colab compatible (path agnostic)

Usage
─────
  # Local
  python src/split_dataset.py \
      --source  data/raw \
      --dest    datasets \
      --train   0.70 \
      --val     0.20 \
      --test    0.10 \
      --seed    42

  # Google Colab
  !python src/split_dataset.py --source /content/raw --dest /content/datasets

Author  : Your Name
Project : Plant Disease YOLOv8
"""

import argparse
import csv
import os
import random
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

from loguru import logger
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_paired_samples(source_dir: Path) -> List[Tuple[Path, Path]]:
    """
    Scan source_dir/images and return (image_path, label_path) pairs
    where both files exist.

    Args:
        source_dir: Root directory containing 'images/' and 'labels/' subfolders.

    Returns:
        List of (image_path, label_path) tuples.
    """
    img_dir = source_dir / "images"
    lbl_dir = source_dir / "labels"

    if not img_dir.exists():
        logger.error(f"Images directory not found: {img_dir}")
        sys.exit(1)

    pairs    = []
    orphans  = []   # images without labels

    for img_file in sorted(img_dir.iterdir()):
        if img_file.suffix.lower() not in IMAGE_EXTS:
            continue

        lbl_file = lbl_dir / img_file.with_suffix(".txt").name

        if lbl_file.exists():
            pairs.append((img_file, lbl_file))
        else:
            orphans.append(img_file.name)

    if orphans:
        logger.warning(
            f"{len(orphans)} image(s) skipped — no matching label found:\n"
            + "\n".join(f"  • {n}" for n in orphans[:10])
            + (f"\n  … and {len(orphans)-10} more" if len(orphans) > 10 else "")
        )

    logger.info(f"Found {len(pairs)} valid image–label pairs")
    return pairs


def split_list(
    items: list,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Tuple[list, list, list]:
    """
    Randomly shuffle and split items into train / val / test.

    Args:
        items       : Full list to split.
        train_ratio : Fraction for training (e.g. 0.70).
        val_ratio   : Fraction for validation (e.g. 0.20).
        seed        : Random seed for reproducibility.

    Returns:
        (train_items, val_items, test_items)
    """
    random.seed(seed)
    shuffled = items[:]
    random.shuffle(shuffled)

    n       = len(shuffled)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)

    train = shuffled[:n_train]
    val   = shuffled[n_train : n_train + n_val]
    test  = shuffled[n_train + n_val :]

    return train, val, test


def copy_pairs(
    pairs: List[Tuple[Path, Path]],
    dest_dir: Path,
    split_name: str,
) -> None:
    """
    Copy image and label files to dest_dir/{split_name}/images|labels/.

    Args:
        pairs      : List of (image_path, label_path).
        dest_dir   : Root destination directory (e.g. datasets/).
        split_name : 'train', 'val', or 'test'.
    """
    img_out = dest_dir / split_name / "images"
    lbl_out = dest_dir / split_name / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    for img_path, lbl_path in tqdm(pairs, desc=f"  Copying {split_name:<5}", unit="file"):
        shutil.copy2(img_path, img_out / img_path.name)
        shutil.copy2(lbl_path, lbl_out / lbl_path.name)


def write_split_report(
    dest_dir: Path,
    splits: dict,
) -> None:
    """
    Write a CSV summary of which files went to which split.

    Args:
        dest_dir : Destination root directory.
        splits   : Dict {split_name: [(img_path, lbl_path), ...]}
    """
    report_path = dest_dir / "split_report.csv"
    with open(report_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "image_file", "label_file"])
        writer.writeheader()
        for split_name, pairs in splits.items():
            for img_path, lbl_path in pairs:
                writer.writerow({
                    "split":      split_name,
                    "image_file": img_path.name,
                    "label_file": lbl_path.name,
                })
    logger.info(f"Split report written to: {report_path}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def run_split(
    source:      str,
    dest:        str,
    train_ratio: float = 0.70,
    val_ratio:   float = 0.20,
    test_ratio:  float = 0.10,
    seed:        int   = 42,
) -> None:
    """
    Execute the full train/val/test split pipeline.

    Args:
        source      : Source directory with images/ and labels/ subfolders.
        dest        : Destination root (e.g. 'datasets/').
        train_ratio : Fraction for training split.
        val_ratio   : Fraction for validation split.
        test_ratio  : Fraction for test split (remainder after train+val).
        seed        : Random seed.
    """
    # ── Validate ratios ───────────────────────────────────────
    total = train_ratio + val_ratio + test_ratio
    if not (0.99 < total < 1.01):
        logger.error(f"Ratios must sum to 1.0, got {total:.3f}")
        sys.exit(1)

    source_path = Path(source)
    dest_path   = Path(dest)

    logger.info("=" * 55)
    logger.info("  Dataset Splitter — Plant Disease YOLOv8")
    logger.info("=" * 55)
    logger.info(f"  Source : {source_path.resolve()}")
    logger.info(f"  Dest   : {dest_path.resolve()}")
    logger.info(f"  Ratios : train={train_ratio}  val={val_ratio}  test={test_ratio}")
    logger.info(f"  Seed   : {seed}")
    logger.info("=" * 55)

    # ── Collect paired samples ────────────────────────────────
    pairs = collect_paired_samples(source_path)
    if not pairs:
        logger.error("No valid image–label pairs found. Aborting.")
        sys.exit(1)

    # ── Split ─────────────────────────────────────────────────
    train_pairs, val_pairs, test_pairs = split_list(
        pairs, train_ratio, val_ratio, seed
    )

    logger.info(f"  Train  : {len(train_pairs):>5} samples")
    logger.info(f"  Val    : {len(val_pairs):>5} samples")
    logger.info(f"  Test   : {len(test_pairs):>5} samples")

    # ── Copy files ────────────────────────────────────────────
    copy_pairs(train_pairs, dest_path, "train")
    copy_pairs(val_pairs,   dest_path, "val")
    copy_pairs(test_pairs,  dest_path, "test")

    # ── Write report ──────────────────────────────────────────
    write_split_report(dest_path, {
        "train": train_pairs,
        "val":   val_pairs,
        "test":  test_pairs,
    })

    logger.success("Split complete!")
    logger.info(f"  Train  → {dest_path / 'train'}")
    logger.info(f"  Val    → {dest_path / 'val'}")
    logger.info(f"  Test   → {dest_path / 'test'}")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split a raw labelled dataset into train/val/test for YOLOv8.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", type=str, required=True,
                        help="Source directory containing images/ and labels/ folders")
    parser.add_argument("--dest",   type=str, default="datasets",
                        help="Destination root directory for split output")
    parser.add_argument("--train",  type=float, default=0.70, help="Train split ratio")
    parser.add_argument("--val",    type=float, default=0.20, help="Validation split ratio")
    parser.add_argument("--test",   type=float, default=0.10, help="Test split ratio")
    parser.add_argument("--seed",   type=int,   default=42,   help="Random seed")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_split(
        source      = args.source,
        dest        = args.dest,
        train_ratio = args.train,
        val_ratio   = args.val,
        test_ratio  = args.test,
        seed        = args.seed,
    )
