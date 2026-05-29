"""
verify_dataset.py
─────────────────────────────────────────────────────────────
Dataset integrity verifier for YOLOv8 plant disease detection.

Checks performed
────────────────
  ✔ Image can be decoded (not corrupt)
  ✔ Every image has a matching label file
  ✔ Every label has a matching image file
  ✔ Label values are in valid YOLO range [0, 1]
  ✔ Class IDs are within the declared range (0 to nc-1)
  ✔ Bounding boxes have positive width and height
  ✔ Class distribution printed per split
  ✔ Results saved to results/verification_report.csv

Usage
─────
  python src/verify_dataset.py \
      --data configs/dataset.yaml \
      --splits train val test

  # Google Colab
  !python src/verify_dataset.py --data /content/configs/dataset.yaml

Author  : Your Name
Project : Plant Disease YOLOv8
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import yaml
from loguru import logger
from tqdm import tqdm

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ─────────────────────────────────────────────────────────────
# CHECK FUNCTIONS
# ─────────────────────────────────────────────────────────────

def check_image(path: Path) -> str | None:
    """Return error string if image is corrupt, else None."""
    img = cv2.imread(str(path))
    if img is None:
        return "corrupt or unreadable"
    if img.size == 0:
        return "zero-size image"
    return None


def check_label_file(label_path: Path, nc: int):
    """
    Parse a YOLO label file and return a list of error strings.

    Validates:
      • File is non-empty (warning only)
      • Exactly 5 fields per line
      • class_id in [0, nc-1]
      • x_c, y_c, w, h in (0, 1]
      • w > 0, h > 0
    """
    errors = []
    if not label_path.exists():
        return [f"label file missing: {label_path.name}"]

    with open(label_path) as f:
        lines = [l.strip() for l in f if l.strip()]

    if not lines:
        errors.append("empty label file (background image — OK if intentional)")
        return errors

    for i, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"line {i}: expected 5 fields, got {len(parts)}")
            continue

        try:
            cls_id = int(parts[0])
            x_c, y_c, w, h = map(float, parts[1:])
        except ValueError:
            errors.append(f"line {i}: non-numeric value")
            continue

        if not (0 <= cls_id < nc):
            errors.append(f"line {i}: class_id={cls_id} out of range [0, {nc-1}]")
        if not (0 < x_c <= 1) or not (0 < y_c <= 1):
            errors.append(f"line {i}: centre ({x_c:.4f},{y_c:.4f}) out of [0,1]")
        if not (0 < w <= 1) or not (0 < h <= 1):
            errors.append(f"line {i}: size ({w:.4f},{h:.4f}) out of (0,1]")

    return errors


# ─────────────────────────────────────────────────────────────
# SPLIT VERIFIER
# ─────────────────────────────────────────────────────────────

def verify_split(
    split_dir: Path,
    split_name: str,
    nc: int,
    class_names: dict,
) -> dict:
    """
    Verify a single split (train / val / test).

    Returns a summary dict with counts and error details.
    """
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"

    summary = {
        "split":          split_name,
        "total_images":   0,
        "ok":             0,
        "corrupt_images": 0,
        "missing_labels": 0,
        "orphan_labels":  0,
        "label_errors":   0,
        "class_dist":     Counter(),
        "issues":         [],
    }

    if not img_dir.exists():
        logger.warning(f"[{split_name}] images/ directory not found: {img_dir}")
        return summary

    image_files = [f for f in sorted(img_dir.iterdir())
                   if f.suffix.lower() in IMAGE_EXTS]
    summary["total_images"] = len(image_files)

    # ── Per-image checks ──────────────────────────────────────
    for img_file in tqdm(image_files, desc=f"  Verifying {split_name:<5}", unit="img"):

        record = {"file": img_file.name, "errors": []}

        # Image integrity
        err = check_image(img_file)
        if err:
            record["errors"].append(f"Image {err}")
            summary["corrupt_images"] += 1

        # Label file
        lbl_file = lbl_dir / img_file.with_suffix(".txt").name
        if not lbl_file.exists():
            record["errors"].append("No matching label file")
            summary["missing_labels"] += 1
        else:
            lbl_errors = check_label_file(lbl_file, nc)
            if lbl_errors:
                record["errors"].extend(lbl_errors)
                summary["label_errors"] += 1
            # Count class occurrences
            with open(lbl_file) as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        try:
                            summary["class_dist"][int(parts[0])] += 1
                        except ValueError:
                            pass

        if record["errors"]:
            summary["issues"].append(record)
        else:
            summary["ok"] += 1

    # ── Orphan labels (labels with no image) ──────────────────
    if lbl_dir.exists():
        img_stems = {f.stem for f in image_files}
        for lbl_file in lbl_dir.glob("*.txt"):
            if lbl_file.stem not in img_stems:
                summary["orphan_labels"] += 1
                summary["issues"].append({
                    "file":   lbl_file.name,
                    "errors": ["Orphan label — no matching image"],
                })

    return summary


# ─────────────────────────────────────────────────────────────
# REPORT
# ─────────────────────────────────────────────────────────────

def print_summary(summaries: list, class_names: dict) -> None:
    """Pretty-print verification results to the console."""
    print()
    print("╔═══════════════════════════════════════════════════╗")
    print("║       DATASET VERIFICATION REPORT                ║")
    print("╚═══════════════════════════════════════════════════╝")

    for s in summaries:
        ok = s["ok"]
        total = s["total_images"]
        emoji = "✅" if s["corrupt_images"] == 0 and s["missing_labels"] == 0 else "⚠️"

        print(f"\n{emoji} [{s['split'].upper()}]  {ok}/{total} images passed")
        print(f"   Corrupt images  : {s['corrupt_images']}")
        print(f"   Missing labels  : {s['missing_labels']}")
        print(f"   Orphan labels   : {s['orphan_labels']}")
        print(f"   Label errors    : {s['label_errors']}")

        if s["class_dist"]:
            print("   Class distribution:")
            for cls_id in sorted(s["class_dist"]):
                name  = class_names.get(cls_id, f"class_{cls_id}")
                count = s["class_dist"][cls_id]
                bar   = "█" * min(40, count // max(1, max(s["class_dist"].values()) // 40))
                print(f"     [{cls_id:>2}] {name:<35} {count:>5}  {bar}")

        if s["issues"]:
            print(f"\n   ⚠ First 5 issues:")
            for issue in s["issues"][:5]:
                print(f"     • {issue['file']}: {'; '.join(issue['errors'])}")

    print()


def save_report_csv(summaries: list, output_path: Path) -> None:
    """Write a flat CSV report of all issues across splits."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in summaries:
        for issue in s["issues"]:
            for err in issue["errors"]:
                rows.append({
                    "split":    s["split"],
                    "file":     issue["file"],
                    "error":    err,
                })
    if not rows:
        rows.append({"split": "ALL", "file": "-", "error": "No issues found ✅"})

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "file", "error"])
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"Report saved: {output_path}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def run_verification(data_yaml: str, splits: list) -> None:
    """
    Load dataset config and run verification across all splits.
    """
    yaml_path = Path(data_yaml)
    if not yaml_path.exists():
        logger.error(f"dataset.yaml not found: {yaml_path}")
        sys.exit(1)

    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)

    nc          = cfg.get("nc", 0)
    class_names = cfg.get("names", {})
    base_path   = Path(cfg.get("path", "."))

    logger.info(f"Dataset: {base_path.resolve()}")
    logger.info(f"Classes: {nc}")

    summaries = []
    for split in splits:
        split_dir = base_path / split
        s = verify_split(split_dir, split, nc, class_names)
        summaries.append(s)

    print_summary(summaries, class_names)
    save_report_csv(summaries, Path("results/verification_report.csv"))

    # Exit with error code if issues found
    total_issues = sum(
        s["corrupt_images"] + s["missing_labels"] + s["label_errors"]
        for s in summaries
    )
    if total_issues > 0:
        logger.warning(f"Verification finished with {total_issues} issue(s).")
        sys.exit(1)
    else:
        logger.success("All checks passed — dataset is clean!")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify YOLOv8 dataset integrity for plant disease detection.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data",   type=str, default="configs/dataset.yaml",
                        help="Path to dataset.yaml")
    parser.add_argument("--splits", type=str, nargs="+", default=["train", "val", "test"],
                        help="Splits to verify")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_verification(args.data, args.splits)
