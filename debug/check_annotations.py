"""
check_annotations.py
═══════════════════════════════════════════════════════════════
Deep annotation inspector.

Reads every label .txt file and gives per-file statistics plus
sample line dumps so you can see exactly what the labels look like.

Usage
─────
  python debug/check_annotations.py
  python debug/check_annotations.py --data configs/dataset.yaml --n 20
  python debug/check_annotations.py --file datasets/train/labels/img001.txt
  python debug/check_annotations.py --fix-ids  # Remap wrong class IDs
"""

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT    = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

RED = "\033[91m"; GRN = "\033[92m"; YEL = "\033[93m"
BLU = "\033[94m"; BOLD = "\033[1m"; RST = "\033[0m"


def load_nc_names(yaml_path: str):
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)
    return int(cfg.get("nc", 1)), cfg.get("names", [])


def inspect_file(txt_path: Path, nc: int, names: list, verbose=True):
    """Return (counter, issue_list) for a single label file."""
    lines   = txt_path.read_text().strip().splitlines()
    lines   = [l for l in lines if l.strip()]
    counter = Counter()
    issues  = []

    if not lines:
        if verbose:
            print(f"  {YEL}[EMPTY]{RST} {txt_path.name}")
        return counter, ["empty"]

    for i, line in enumerate(lines):
        parts = line.strip().split()
        if len(parts) < 5:
            issues.append(f"line {i+1}: too few fields ({len(parts)}): '{line}'")
            continue
        try:
            cls = int(parts[0])
            xc, yc, w, h = float(parts[1]), float(parts[2]), \
                           float(parts[3]), float(parts[4])
        except ValueError as e:
            issues.append(f"line {i+1}: parse error: {e}")
            continue

        counter[cls] += 1

        if cls < 0 or cls >= nc:
            issues.append(f"line {i+1}: invalid class {cls} (nc={nc})")
        for v, vn in [(xc,"xc"),(yc,"yc"),(w,"w"),(h,"h")]:
            if not (0 < v <= 1):
                issues.append(f"line {i+1}: {vn}={v:.5f} out of (0,1]")
        if w == 0 or h == 0:
            issues.append(f"line {i+1}: zero-area box w={w} h={h}")

    if verbose and issues:
        print(f"  {RED}[ISSUE]{RST} {txt_path.name} → {issues[0]}")
    elif verbose:
        clsstr = ", ".join(
            f"cls{c}({n})" for c, n in sorted(counter.items())
        )
        print(f"  {GRN}[OK]{RST} {txt_path.name} — {sum(counter.values())} "
              f"boxes: {clsstr}")

    return counter, issues


def scan_split(img_dir: Path, lbl_dir: Path, nc: int, names: list,
               sample_n: int = 10, verbose: bool = True):
    IMG_EXT = {".jpg",".jpeg",".png",".bmp",".webp"}
    all_imgs = sorted([f for f in img_dir.iterdir()
                       if f.suffix.lower() in IMG_EXT])
    sample   = random.sample(all_imgs, min(sample_n, len(all_imgs)))

    total_counter = Counter()
    all_issues    = []

    for img in sample:
        lbl = lbl_dir / (img.stem + ".txt")
        if not lbl.exists():
            print(f"  {RED}[MISSING LABEL]{RST} {img.name}")
            all_issues.append(f"missing label: {img.name}")
            continue
        c, iss = inspect_file(lbl, nc, names, verbose)
        total_counter += c
        all_issues.extend(iss)

    return total_counter, all_issues


def full_scan(lbl_dir: Path, nc: int, names: list):
    """Scan ALL label files and return global stats."""
    total_counter  = Counter()
    total_issues   = []
    class_zero_all = 0

    txt_files = list(lbl_dir.glob("*.txt"))
    print(f"\n{BLU}Scanning {len(txt_files)} label files in {lbl_dir}…{RST}")

    for txt in txt_files:
        c, iss = inspect_file(txt, nc, names, verbose=False)
        total_counter += c
        total_issues.extend(iss)
        class_zero_all += c.get(0, 0)

    total_boxes = sum(total_counter.values())
    cls0_pct    = 100 * class_zero_all / max(total_boxes, 1)

    print(f"\n{BOLD}  Full scan of {lbl_dir.name}:{RST}")
    print(f"  Total label files : {len(txt_files)}")
    print(f"  Total boxes       : {total_boxes}")
    print(f"  Unique classes    : {sorted(total_counter.keys())}")
    print(f"  Class 0 fraction  : {cls0_pct:.1f}%")
    print()
    for cls_id in sorted(total_counter):
        name = names[cls_id] if cls_id < len(names) else f"class_{cls_id}"
        pct  = 100 * total_counter[cls_id] / max(total_boxes, 1)
        bar  = "█" * int(pct / 2)
        col  = RED if cls_id < 0 or cls_id >= nc else GRN
        print(f"  {col}cls {cls_id:>3}  {name:<25}  "
              f"{total_counter[cls_id]:>7}  {pct:5.1f}%  {bar}{RST}")

    if len(total_counter) == 1 and 0 in total_counter:
        print(f"\n  {RED}{BOLD}★ CRITICAL: ALL boxes are class 0 — "
              f"this is the 'same prediction' root cause! ★{RST}")
        print(f"  {YEL}Fix: Check your label creation script for class ID offset errors.{RST}")
    elif len(total_counter) == 0:
        print(f"\n  {RED}{BOLD}★ CRITICAL: NO annotations found! ★{RST}")
    else:
        print(f"\n  {GRN}Multiple classes found — annotation diversity looks OK.{RST}")

    if total_issues:
        print(f"\n  {YEL}Issues found: {len(total_issues)}{RST}")
        for iss in total_issues[:10]:
            print(f"    {YEL}→ {iss}{RST}")

    return total_counter


def resolve_splits(yaml_path: str):
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)
    base = Path(cfg.get("path", ROOT))
    if not base.is_absolute():
        base = ROOT / base
    out = {}
    for split in ["train","val","test"]:
        rel = cfg.get(split)
        if rel is None: continue
        img_dir = base / rel / "images" if not rel.endswith("images") else base/rel
        lbl_dir = Path(str(img_dir).replace("images","labels"))
        if img_dir.exists() and lbl_dir.exists():
            out[split] = (img_dir, lbl_dir)
    return out, int(cfg.get("nc",1)), cfg.get("names",[])


def main():
    parser = argparse.ArgumentParser(
        description="Deep annotation inspector for YOLOv8 plant disease project.")
    parser.add_argument("--data", default=str(ROOT/"configs"/"dataset.yaml"))
    parser.add_argument("--file", default=None, help="Inspect a single .txt file")
    parser.add_argument("--n",    type=int, default=10,
                        help="Sample size for verbose check")
    parser.add_argument("--full", action="store_true",
                        help="Scan ALL label files (slow on large datasets)")
    args = parser.parse_args()

    print(f"\n{BOLD}{'═'*55}{RST}")
    print(f"{BOLD}  YOLOv8 Annotation Inspector{RST}")
    print(f"{BOLD}{'═'*55}{RST}\n")

    splits, nc, names = resolve_splits(args.data)
    print(f"nc={nc}, names={names}\n")

    # Single file
    if args.file:
        txt = Path(args.file)
        if not txt.exists():
            print(f"{RED}File not found: {txt}{RST}")
            sys.exit(1)
        print(f"Inspecting: {txt}")
        lines = txt.read_text().strip().splitlines()
        print(f"Lines: {len(lines)}\nContent:")
        for i, l in enumerate(lines):
            print(f"  {i+1}: {l}")
        inspect_file(txt, nc, names)
        return

    for split, (img_dir, lbl_dir) in splits.items():
        print(f"\n{BOLD}── {split.upper()} SPLIT ──{RST}")
        print(f"   images: {img_dir}")
        print(f"   labels: {lbl_dir}")

        if args.full:
            full_scan(lbl_dir, nc, names)
        else:
            print(f"\n  Sampling {args.n} files:")
            c, _ = scan_split(img_dir, lbl_dir, nc, names, args.n)
            total = sum(c.values())
            if total:
                print(f"\n  Sample class breakdown:")
                for cls_id in sorted(c):
                    nm = names[cls_id] if cls_id < len(names) else f"class_{cls_id}"
                    print(f"    cls {cls_id}: {c[cls_id]} ({100*c[cls_id]/total:.1f}%)  [{nm}]")

    print(f"\n{GRN}Tip: Run with --full to scan ALL label files.{RST}")


if __name__ == "__main__":
    main()
