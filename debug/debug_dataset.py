"""
debug_dataset.py
═══════════════════════════════════════════════════════════════
MASTER DATASET DEBUGGER — Run this FIRST when YOLO gives the
same prediction for every image.

Checks performed (in order of likelihood for "same prediction" bug):

  [1] Annotation label distribution  ← #1 cause: all labels = class 0
  [2] Folder structure & file counts
  [3] Missing / empty label files
  [4] Invalid class IDs (> nc)
  [5] Bounding box coordinate validity (must be 0–1)
  [6] Image ↔ label file pairing
  [7] dataset.yaml integrity
  [8] Class balance ratio
  [9] Duplicate images
  [10] Corrupted images

Outputs:
  • Coloured terminal report
  • debug/dataset_debug_report.txt
  • debug/class_distribution.csv
  • EXIT CODE 0 = all clear, EXIT CODE 1 = issues found

Usage
─────
  python debug/debug_dataset.py
  python debug/debug_dataset.py --data configs/dataset.yaml
  python debug/debug_dataset.py --data configs/dataset.yaml --split train
  python debug/debug_dataset.py --fix-empty   # Remove empty label files

Author  : Debugging Module
Project : Plant Disease YOLOv8
"""

import argparse
import csv
import hashlib
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

# ── ANSI colours ──────────────────────────────────────────────
RED   = "\033[91m"; GRN = "\033[92m"; YEL = "\033[93m"
BLU   = "\033[94m"; MAG = "\033[95m"; CYN = "\033[96m"
BOLD  = "\033[1m";  RST = "\033[0m"

ROOT     = Path(__file__).resolve().parent.parent
DBG_DIR  = ROOT / "debug"
DBG_DIR.mkdir(exist_ok=True)

ISSUES   = []   # accumulated issue strings
WARNINGS = []
PASSED   = []


def _log(tag, colour, msg, store=None):
    line = f"{colour}{BOLD}[{tag}]{RST} {msg}"
    print(line)
    if store is not None:
        store.append(f"[{tag}] {msg}")


def ok(msg):   _log("PASS", GRN, msg, PASSED)
def warn(msg): _log("WARN", YEL, msg, WARNINGS)
def fail(msg): _log("FAIL", RED, msg, ISSUES)
def info(msg): print(f"{BLU}[INFO]{RST} {msg}")


# ════════════════════════════════════════════════════════════
# 1. LOAD dataset.yaml
# ════════════════════════════════════════════════════════════

def load_yaml(yaml_path: str) -> dict:
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)

    info(f"Loaded: {yaml_path}")
    info(f"  path  : {cfg.get('path','<not set>')}")
    info(f"  train : {cfg.get('train','<not set>')}")
    info(f"  val   : {cfg.get('val','<not set>')}")
    info(f"  test  : {cfg.get('test','<not set>')}")
    info(f"  nc    : {cfg.get('nc','<not set>')}")
    info(f"  names : {cfg.get('names','<not set>')}")
    return cfg


# ════════════════════════════════════════════════════════════
# 2. RESOLVE SPLIT PATHS
# ════════════════════════════════════════════════════════════

def resolve_split_paths(cfg: dict) -> dict:
    """Return {split_name: (images_dir, labels_dir)} for all splits."""
    base = Path(cfg.get("path", ROOT))
    if not base.is_absolute():
        base = ROOT / base

    splits = {}
    for split in ["train", "val", "test"]:
        rel = cfg.get(split)
        if rel is None:
            continue
        img_dir = base / rel / "images" if not rel.endswith("images") else base / rel
        lbl_dir = Path(str(img_dir).replace("images", "labels"))
        splits[split] = (img_dir, lbl_dir)
    return splits


# ════════════════════════════════════════════════════════════
# 3. CHECK FOLDER STRUCTURE
# ════════════════════════════════════════════════════════════

def check_folders(splits: dict) -> None:
    print(f"\n{BOLD}{'─'*55}{RST}")
    print(f"{BOLD}  CHECK 1 — Folder Structure{RST}")
    print(f"{BOLD}{'─'*55}{RST}")

    for split, (img_dir, lbl_dir) in splits.items():
        if img_dir.exists():
            imgs = list(img_dir.glob("*"))
            imgs = [f for f in imgs if f.suffix.lower()
                    in {".jpg",".jpeg",".png",".bmp",".webp"}]
            ok(f"{split}/images/ — {len(imgs)} images")
        else:
            fail(f"{split}/images/ NOT FOUND: {img_dir}")

        if lbl_dir.exists():
            lbls = list(lbl_dir.glob("*.txt"))
            ok(f"{split}/labels/ — {len(lbls)} label files")
        else:
            fail(f"{split}/labels/ NOT FOUND: {lbl_dir}")


# ════════════════════════════════════════════════════════════
# 4. CHECK IMAGE ↔ LABEL PAIRING
# ════════════════════════════════════════════════════════════

def check_pairing(splits: dict) -> dict:
    """Returns {split: (img_list, missing_labels, orphan_labels)}."""
    print(f"\n{BOLD}{'─'*55}{RST}")
    print(f"{BOLD}  CHECK 2 — Image ↔ Label Pairing{RST}")
    print(f"{BOLD}{'─'*55}{RST}")

    summary = {}
    for split, (img_dir, lbl_dir) in splits.items():
        if not img_dir.exists() or not lbl_dir.exists():
            continue
        IMG_EXT = {".jpg",".jpeg",".png",".bmp",".webp"}
        imgs  = {f.stem: f for f in img_dir.iterdir()
                 if f.suffix.lower() in IMG_EXT}
        lbls  = {f.stem: f for f in lbl_dir.glob("*.txt")}

        missing = [imgs[s] for s in imgs if s not in lbls]
        orphans = [lbls[s] for s in lbls if s not in imgs]

        if missing:
            fail(f"{split}: {len(missing)} images have NO label file")
            for f in missing[:5]:
                print(f"    Missing: {f.name}")
            if len(missing) > 5:
                print(f"    … and {len(missing)-5} more")
        else:
            ok(f"{split}: all images have matching label files")

        if orphans:
            warn(f"{split}: {len(orphans)} label files have no image (orphans)")
        else:
            ok(f"{split}: no orphan label files")

        summary[split] = (list(imgs.values()), missing, orphans)

    return summary


# ════════════════════════════════════════════════════════════
# 5. CHECK LABELS — THE MAIN CULPRIT
# ════════════════════════════════════════════════════════════

def check_labels(splits: dict, nc: int) -> dict:
    """
    ★ Most common cause of 'same prediction for every image' ★

    Checks:
      a) All annotations are class 0 → model only learns class 0
      b) Empty label files → model sees no objects
      c) Invalid class ID > nc-1
      d) Coordinates outside [0,1]
      e) Zero-area boxes (w=0 or h=0)

    Returns {split: Counter(class_id → count)}
    """
    print(f"\n{BOLD}{'─'*55}{RST}")
    print(f"{BOLD}  CHECK 3 — Label Content (★ MOST CRITICAL ★){RST}")
    print(f"{BOLD}{'─'*55}{RST}")

    all_class_counts = defaultdict(int)
    report = {}

    for split, (img_dir, lbl_dir) in splits.items():
        if not lbl_dir.exists():
            continue
        info(f"\nScanning {split} labels…")

        counter         = Counter()
        empty_files     = []
        invalid_cls     = []
        bad_coords      = []
        zero_area       = []
        total_boxes     = 0

        for txt in lbl_dir.glob("*.txt"):
            lines = txt.read_text().strip().splitlines()
            lines = [l for l in lines if l.strip()]

            if not lines:
                empty_files.append(txt.name)
                continue

            for i, line in enumerate(lines):
                parts = line.strip().split()
                if len(parts) < 5:
                    bad_coords.append(f"{txt.name}:{i+1} too few fields: '{line}'")
                    continue
                try:
                    cls_id = int(parts[0])
                    xc, yc, w, h = map(float, parts[1:5])
                except ValueError:
                    bad_coords.append(f"{txt.name}:{i+1} non-numeric: '{line}'")
                    continue

                counter[cls_id] += 1
                total_boxes     += 1

                # Invalid class ID
                if cls_id < 0 or cls_id >= nc:
                    invalid_cls.append(f"{txt.name}:{i+1} cls={cls_id} (nc={nc})")

                # Coordinates must be in (0, 1]
                for v, name in [(xc,"xc"),(yc,"yc"),(w,"w"),(h,"h")]:
                    if not (0 <= v <= 1):
                        bad_coords.append(
                            f"{txt.name}:{i+1} {name}={v:.4f} out of [0,1]")
                        break

                # Zero area
                if w == 0 or h == 0:
                    zero_area.append(f"{txt.name}:{i+1} w={w} h={h}")

        # ── Report ────────────────────────────────────────────
        if empty_files:
            warn(f"{split}: {len(empty_files)} EMPTY label files "
                 f"(background-only images are OK, but verify)")
            for f in empty_files[:3]:
                print(f"    {YEL}{f}{RST}")

        if invalid_cls:
            fail(f"{split}: {len(invalid_cls)} annotations with INVALID class ID")
            for e in invalid_cls[:5]:
                print(f"    {RED}{e}{RST}")

        if bad_coords:
            fail(f"{split}: {len(bad_coords)} annotations with BAD coordinates")
            for e in bad_coords[:5]:
                print(f"    {RED}{e}{RST}")

        if zero_area:
            fail(f"{split}: {len(zero_area)} ZERO-AREA boxes")

        # Class distribution
        info(f"\n  {split} class distribution ({total_boxes} total boxes):")
        for cls_id in sorted(counter):
            pct = 100 * counter[cls_id] / max(total_boxes, 1)
            bar = "█" * int(pct / 2)
            print(f"    cls {cls_id:>3}: {counter[cls_id]:>6}  {pct:5.1f}%  {bar}")
            all_class_counts[cls_id] += counter[cls_id]

        # ★ KEY DIAGNOSTIC ★
        if len(counter) == 1:
            only_cls = list(counter.keys())[0]
            fail(
                f"{split}: ALL {total_boxes} boxes are class {only_cls} only! "
                f"→ This causes 'same prediction for every image'. "
                f"Check label conversion script!"
            )
        elif len(counter) == 0:
            fail(f"{split}: ZERO annotated boxes found!")
        else:
            ok(f"{split}: {len(counter)} distinct classes found")

        report[split] = counter

    # Global class balance
    total = sum(all_class_counts.values())
    if total > 0:
        print(f"\n{BOLD}  Overall class distribution (all splits):{RST}")
        max_count = max(all_class_counts.values())
        min_count = min(all_class_counts.values())
        ratio = max_count / max(min_count, 1)
        for cls_id in sorted(all_class_counts):
            pct = 100 * all_class_counts[cls_id] / total
            print(f"    cls {cls_id:>3}: {all_class_counts[cls_id]:>7}  {pct:5.1f}%")
        if ratio > 10:
            warn(f"Class imbalance ratio {ratio:.1f}× (max/min). "
                 f"Consider class_weights or oversampling.")
        else:
            ok(f"Class balance ratio: {ratio:.1f}× (acceptable < 10×)")

    return report


# ════════════════════════════════════════════════════════════
# 6. CHECK FOR DUPLICATE IMAGES
# ════════════════════════════════════════════════════════════

def check_duplicates(splits: dict) -> None:
    print(f"\n{BOLD}{'─'*55}{RST}")
    print(f"{BOLD}  CHECK 4 — Duplicate Images{RST}")
    print(f"{BOLD}{'─'*55}{RST}")

    IMG_EXT = {".jpg",".jpeg",".png",".bmp",".webp"}
    hashes  = defaultdict(list)

    for split, (img_dir, _) in splits.items():
        if not img_dir.exists():
            continue
        for f in img_dir.iterdir():
            if f.suffix.lower() not in IMG_EXT:
                continue
            try:
                h = hashlib.md5(f.read_bytes()).hexdigest()
                hashes[h].append((split, f.name))
            except Exception:
                pass

    dupes = {h: files for h, files in hashes.items() if len(files) > 1}
    if dupes:
        warn(f"Found {len(dupes)} duplicate image groups "
             f"(same bytes, different filenames)")
        for h, files in list(dupes.items())[:5]:
            print(f"    {YEL}{files}{RST}")
    else:
        ok("No duplicate images detected")


# ════════════════════════════════════════════════════════════
# 7. CHECK CORRUPTED IMAGES
# ════════════════════════════════════════════════════════════

def check_images(splits: dict) -> None:
    print(f"\n{BOLD}{'─'*55}{RST}")
    print(f"{BOLD}  CHECK 5 — Image Integrity{RST}")
    print(f"{BOLD}{'─'*55}{RST}")

    try:
        import cv2
    except ImportError:
        warn("OpenCV not installed — skipping image integrity check")
        return

    IMG_EXT = {".jpg",".jpeg",".png",".bmp",".webp"}
    bad_imgs = []

    for split, (img_dir, _) in splits.items():
        if not img_dir.exists():
            continue
        imgs = [f for f in img_dir.iterdir()
                if f.suffix.lower() in IMG_EXT]
        for f in imgs:
            try:
                img = cv2.imread(str(f))
                if img is None:
                    bad_imgs.append((split, f.name, "cv2.imread returned None"))
                    continue
                if img.size == 0:
                    bad_imgs.append((split, f.name, "zero-size image"))
            except Exception as e:
                bad_imgs.append((split, f.name, str(e)))

    if bad_imgs:
        fail(f"{len(bad_imgs)} corrupted/unreadable images found")
        for split, name, reason in bad_imgs[:10]:
            print(f"    {RED}{split}/{name}: {reason}{RST}")
    else:
        ok("All images readable by OpenCV")


# ════════════════════════════════════════════════════════════
# 8. TRAIN / VAL LEAKAGE CHECK
# ════════════════════════════════════════════════════════════

def check_leakage(splits: dict) -> None:
    print(f"\n{BOLD}{'─'*55}{RST}")
    print(f"{BOLD}  CHECK 6 — Train / Val Leakage{RST}")
    print(f"{BOLD}{'─'*55}{RST}")

    IMG_EXT = {".jpg",".jpeg",".png",".bmp",".webp"}
    stem_sets = {}
    for split, (img_dir, _) in splits.items():
        if img_dir.exists():
            stem_sets[split] = {f.stem for f in img_dir.iterdir()
                                if f.suffix.lower() in IMG_EXT}

    splits_list = list(stem_sets.keys())
    for i in range(len(splits_list)):
        for j in range(i+1, len(splits_list)):
            s1, s2 = splits_list[i], splits_list[j]
            overlap = stem_sets[s1] & stem_sets[s2]
            if overlap:
                fail(f"DATA LEAKAGE: {len(overlap)} images appear in "
                     f"BOTH {s1} AND {s2}")
                for name in list(overlap)[:5]:
                    print(f"    {RED}{name}{RST}")
            else:
                ok(f"No overlap between {s1} and {s2}")


# ════════════════════════════════════════════════════════════
# 9. SAVE REPORT
# ════════════════════════════════════════════════════════════

def save_report(class_report: dict, cfg: dict) -> None:
    report_path = DBG_DIR / "dataset_debug_report.txt"
    csv_path    = DBG_DIR / "class_distribution.csv"

    with open(report_path, "w") as f:
        f.write("DATASET DEBUG REPORT\n" + "="*50 + "\n\n")
        f.write(f"dataset.yaml: nc={cfg.get('nc')}, names={cfg.get('names')}\n\n")
        f.write(f"PASSED ({len(PASSED)}):\n")
        for p in PASSED:
            f.write(f"  ✓ {p}\n")
        f.write(f"\nWARNINGS ({len(WARNINGS)}):\n")
        for w in WARNINGS:
            f.write(f"  ⚠ {w}\n")
        f.write(f"\nFAILURES ({len(ISSUES)}):\n")
        for e in ISSUES:
            f.write(f"  ✗ {e}\n")
    print(f"\n{GRN}Report saved → {report_path}{RST}")

    # CSV
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split","class_id","count"])
        for split, counter in class_report.items():
            for cls_id, cnt in sorted(counter.items()):
                w.writerow([split, cls_id, cnt])
    print(f"{GRN}Class CSV  → {csv_path}{RST}")


# ════════════════════════════════════════════════════════════
# FINAL DIAGNOSIS
# ════════════════════════════════════════════════════════════

def print_diagnosis() -> int:
    print(f"\n{'═'*55}")
    print(f"{BOLD}  DIAGNOSIS SUMMARY{RST}")
    print(f"{'═'*55}")
    print(f"  {GRN}PASSED  : {len(PASSED)}{RST}")
    print(f"  {YEL}WARNINGS: {len(WARNINGS)}{RST}")
    print(f"  {RED}FAILURES: {len(ISSUES)}{RST}")

    if ISSUES:
        print(f"\n{RED}{BOLD}  ★ MOST LIKELY ROOT CAUSES FOR 'SAME PREDICTION' BUG:{RST}")
        for i, issue in enumerate(ISSUES, 1):
            print(f"  {i}. {issue}")

        print(f"\n{YEL}{BOLD}  RECOMMENDED FIXES (in order):{RST}")
        print("  1. Run: python debug/check_annotations.py --data configs/dataset.yaml")
        print("  2. Run: python debug/visualize_labels.py  (inspect 10 random boxes)")
        print("  3. Run: python debug/class_distribution.py (check all classes present)")
        print("  4. If all labels are class 0: re-run your label conversion script")
        print("  5. Re-train with: python src/train.py --experiment yolov8s_augmented")
        return 1

    print(f"\n{GRN}{BOLD}  Dataset looks healthy. Issue is likely in training config.")
    print(f"  Run: python debug/check_annotations.py --visualize{RST}")
    return 0


# ════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Master dataset debugger for YOLOv8 plant disease project.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data",       default=str(ROOT/"configs"/"dataset.yaml"))
    parser.add_argument("--split",      default=None,
                        help="Limit to one split: train / val / test")
    parser.add_argument("--fix-empty",  action="store_true",
                        help="Delete empty label files")
    args = parser.parse_args()

    print(f"\n{BOLD}{'═'*55}{RST}")
    print(f"{BOLD}  YOLOv8 Dataset Debugger — Plant Disease Project{RST}")
    print(f"{BOLD}{'═'*55}{RST}\n")

    if not Path(args.data).exists():
        fail(f"dataset.yaml not found: {args.data}")
        sys.exit(1)

    cfg    = load_yaml(args.data)
    nc     = int(cfg.get("nc", 1))
    splits = resolve_split_paths(cfg)

    if args.split:
        splits = {k: v for k, v in splits.items() if k == args.split}

    check_folders(splits)
    check_pairing(splits)
    class_report = check_labels(splits, nc)
    check_duplicates(splits)
    check_images(splits)
    check_leakage(splits)
    save_report(class_report, cfg)

    exit_code = print_diagnosis()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
