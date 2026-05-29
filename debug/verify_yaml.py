"""
verify_yaml.py
═══════════════════════════════════════════════════════════════
Validates dataset.yaml configuration for YOLOv8.

Checks:
  - Required keys (nc, names, train, val)
  - nc matches len(names)
  - All paths resolve and exist
  - No absolute paths (bad for portability)
  - train != val (accidental same-split bug)

Usage
─────
  python debug/verify_yaml.py
  python debug/verify_yaml.py --data configs/dataset.yaml --fix
"""

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

RED  = "\033[91m"; GRN = "\033[92m"; YEL = "\033[93m"
BOLD = "\033[1m";  RST = "\033[0m"

ISSUES   = []
WARNINGS = []
PASSED   = []

def ok(m):   print(f"{GRN}[PASS]{RST} {m}"); PASSED.append(m)
def warn(m): print(f"{YEL}[WARN]{RST} {m}"); WARNINGS.append(m)
def fail(m): print(f"{RED}[FAIL]{RST} {m}"); ISSUES.append(m)


def verify(yaml_path: str, fix: bool = False) -> bool:
    path = Path(yaml_path)
    if not path.exists():
        fail(f"dataset.yaml not found: {yaml_path}")
        return False

    with open(path) as f:
        raw = f.read()

    try:
        cfg = yaml.safe_load(raw)
    except yaml.YAMLError as e:
        fail(f"YAML parse error: {e}")
        return False

    ok("YAML parses without errors")

    # ── Required keys ────────────────────────────────────────
    for key in ["nc", "names", "train", "val"]:
        if key not in cfg:
            fail(f"Missing required key: '{key}'")
        else:
            ok(f"Key '{key}' present: {cfg[key]}")

    # ── nc vs names length ───────────────────────────────────
    nc    = cfg.get("nc", None)
    names = cfg.get("names", [])
    if nc is not None and names:
        if int(nc) != len(names):
            fail(f"nc={nc} but len(names)={len(names)} — MISMATCH! "
                 f"Model will use wrong number of classes.")
            if fix:
                cfg["nc"] = len(names)
                warn(f"Auto-fix: setting nc={len(names)}")
        else:
            ok(f"nc={nc} matches len(names)={len(names)}")

    # ── Path resolution ──────────────────────────────────────
    base = Path(cfg.get("path", str(ROOT)))
    if not Path(base).is_absolute():
        base = ROOT / base
        warn(f"'path' is relative → resolved to: {base}")

    for split in ["train","val","test"]:
        rel = cfg.get(split)
        if rel is None:
            if split == "test":
                warn("No 'test' split defined (OK if not needed)")
            continue

        img_dir = base / rel / "images" if not rel.endswith("images") else base/rel
        lbl_dir = Path(str(img_dir).replace("images","labels"))

        if img_dir.exists():
            n = len([f for f in img_dir.iterdir()
                     if f.suffix.lower() in {".jpg",".jpeg",".png",".bmp"}])
            ok(f"{split}/images/ exists — {n} images")
        else:
            fail(f"{split}/images/ does NOT exist: {img_dir}")

        if lbl_dir.exists():
            n = len(list(lbl_dir.glob("*.txt")))
            ok(f"{split}/labels/ exists — {n} label files")
        else:
            fail(f"{split}/labels/ does NOT exist: {lbl_dir}")

    # ── Train == Val check ───────────────────────────────────
    if cfg.get("train") == cfg.get("val"):
        fail("train and val paths are IDENTICAL — model will overfit instantly!")

    # ── Absolute path portability ────────────────────────────
    for split in ["train","val","test","path"]:
        v = cfg.get(split,"")
        if v and Path(str(v)).is_absolute():
            warn(f"'{split}' uses an absolute path ({v}). "
                 f"Use relative paths for portability.")

    # ── Print expected config ─────────────────────────────────
    print(f"\n{BOLD}  Ideal dataset.yaml template:{RST}")
    print("""
  path: ../datasets          # relative to project root
  train: train/images
  val:   val/images
  test:  test/images
  nc: 10
  names:
    - Healthy
    - Bacterial_Spot
    - Early_Blight
    - Late_Blight
    - Leaf_Mold
    - Septoria_Leaf_Spot
    - Spider_Mites
    - Target_Spot
    - TYLCV
    - Mosaic_Virus
""")

    # ── Save fixed YAML ──────────────────────────────────────
    if fix and ISSUES:
        fixed_path = path.parent / (path.stem + "_fixed.yaml")
        with open(fixed_path, "w") as f:
            yaml.dump(cfg, f, default_flow_style=False)
        print(f"{YEL}Fixed YAML saved → {fixed_path}{RST}")

    # ── Summary ───────────────────────────────────────────────
    print(f"\n{'═'*45}")
    print(f"  PASSED : {len(PASSED)}")
    print(f"  WARNS  : {len(WARNINGS)}")
    print(f"  FAILED : {len(ISSUES)}")
    if ISSUES:
        print(f"\n{RED}Fix these issues before training:{RST}")
        for e in ISSUES:
            print(f"  ✗ {e}")
        return False
    print(f"\n{GRN}dataset.yaml is valid!{RST}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Validate dataset.yaml for YOLOv8 plant disease project.")
    parser.add_argument("--data", default=str(ROOT/"configs"/"dataset.yaml"))
    parser.add_argument("--fix",  action="store_true",
                        help="Write a corrected *_fixed.yaml")
    args = parser.parse_args()

    print(f"\n{BOLD}{'═'*45}{RST}")
    print(f"{BOLD}  YOLOv8 dataset.yaml Verifier{RST}")
    print(f"{BOLD}{'═'*45}{RST}\n")

    ok_result = verify(args.data, args.fix)
    sys.exit(0 if ok_result else 1)


if __name__ == "__main__":
    main()
