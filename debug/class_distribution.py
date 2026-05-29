"""
class_distribution.py
═══════════════════════════════════════════════════════════════
Plots and prints the class distribution across train/val/test.

Shows:
  - Bar chart per split
  - Imbalance ratio
  - Recommendations for class weighting

Usage
─────
  python debug/class_distribution.py
  python debug/class_distribution.py --data configs/dataset.yaml
  python debug/class_distribution.py --save   # Save chart to debug/
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
DBG  = ROOT / "debug"
sys.path.insert(0, str(ROOT / "src"))


def load_cfg(yaml_path: str):
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)
    base = Path(cfg.get("path", ROOT))
    if not base.is_absolute():
        base = ROOT / base
    return cfg, base, int(cfg.get("nc",1)), cfg.get("names",[])


def count_classes(lbl_dir: Path, nc: int) -> Counter:
    counter = Counter()
    if not lbl_dir.exists():
        return counter
    for txt in lbl_dir.glob("*.txt"):
        for line in txt.read_text().strip().splitlines():
            parts = line.strip().split()
            if len(parts) < 1: continue
            try:
                c = int(parts[0])
                if 0 <= c < nc:
                    counter[c] += 1
            except ValueError:
                pass
    return counter


def plot_distribution(data: dict, names: list, nc: int,
                      save_path: Path = None) -> None:
    """data = {split: Counter}"""
    splits    = list(data.keys())
    n_classes = nc
    x         = np.arange(n_classes)
    width     = 0.8 / max(len(splits), 1)
    colours   = ["#2196F3","#F44336","#4CAF50"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Class Distribution — Plant Disease Dataset",
                 fontsize=14, fontweight="bold")

    # ── Left: Grouped bar per split ──
    ax = axes[0]
    for i, (split, counter) in enumerate(data.items()):
        vals  = [counter.get(c, 0) for c in range(n_classes)]
        offset = (i - len(splits)/2 + 0.5) * width
        bars   = ax.bar(x + offset, vals, width, label=split,
                        color=colours[i % len(colours)], alpha=0.85)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.5, str(v),
                        ha="center", va="bottom", fontsize=6)

    ax.set_xlabel("Class"); ax.set_ylabel("Box Count")
    ax.set_title("Boxes per Class per Split")
    ax.set_xticks(x)
    xlabels = [f"{i}\n{names[i][:12]}" if i < len(names) else str(i)
               for i in range(n_classes)]
    ax.set_xticklabels(xlabels, fontsize=7, rotation=30, ha="right")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ── Right: Pie chart of train distribution ──
    ax2 = axes[1]
    train_counter = data.get("train", Counter())
    if train_counter:
        sizes  = [train_counter.get(c, 0) for c in range(n_classes)]
        labels = [f"{names[c][:14] if c < len(names) else c}\n({sizes[c]})"
                  for c in range(n_classes) if sizes[c] > 0]
        vals_nz = [s for s in sizes if s > 0]
        ax2.pie(vals_nz, labels=labels, autopct="%1.1f%%", startangle=140,
                textprops={"fontsize": 7})
        ax2.set_title("Train Set Class Proportions")
    else:
        ax2.text(0.5, 0.5, "No train data found",
                 ha="center", va="center", transform=ax2.transAxes)

    plt.tight_layout()

    out = save_path or DBG / "class_distribution.png"
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart saved → {out}")


def print_recommendations(data: dict, nc: int) -> None:
    train = data.get("train", Counter())
    if not train: return

    total    = sum(train.values())
    counts   = [train.get(c, 0) for c in range(nc)]
    max_c    = max(counts) if counts else 0
    min_c    = min(c for c in counts if c > 0) if counts else 1
    ratio    = max_c / max(min_c, 1)
    dominant = counts.index(max_c)

    print("\n" + "═"*55)
    print("  CLASS BALANCE REPORT")
    print("═"*55)
    for c, cnt in enumerate(counts):
        if cnt == 0: continue
        pct = 100 * cnt / total
        bar = "█" * int(pct / 2)
        print(f"  cls {c:>2}: {cnt:>7}  {pct:5.1f}%  {bar}")

    print(f"\n  Imbalance ratio (max/min): {ratio:.1f}×")

    if len([c for c in counts if c > 0]) == 1:
        print(f"\n  \033[91m★ CRITICAL: Only class {dominant} has annotations!")
        print(f"     Model will always predict class {dominant}.")
        print(f"     → Fix label conversion. All class IDs may be wrong.\033[0m")
    elif ratio > 20:
        print(f"\n  \033[93m⚠ HIGH imbalance ({ratio:.0f}×). Add to dataset.yaml:\033[0m")
        weights = [max_c / max(c, 1) for c in counts]
        w_str   = "[" + ", ".join(f"{w:.2f}" for w in weights) + "]"
        print(f"    cls_weights: {w_str}")
    elif ratio > 10:
        print(f"\n  \033[93m⚠ Moderate imbalance ({ratio:.0f}×). Consider oversampling "
              f"or class_weights.\033[0m")
    else:
        print(f"\n  \033[92m✓ Class balance is acceptable ({ratio:.1f}×).\033[0m")

    # Train/val/test size check
    for split, counter in data.items():
        n = sum(counter.values())
        n_files = sum(1 for _ in counter.elements())
        if n < 100:
            print(f"\n  \033[93m⚠ {split}: only {n} boxes — very small dataset.\033[0m")
        elif n < 500:
            print(f"\n  \033[93m⚠ {split}: {n} boxes — may be insufficient for 10 classes.\033[0m")


def main():
    parser = argparse.ArgumentParser(
        description="Class distribution analyser for YOLOv8 dataset.")
    parser.add_argument("--data", default=str(ROOT/"configs"/"dataset.yaml"))
    parser.add_argument("--save", action="store_true",
                        help="Always save chart (default: always saves)")
    args = parser.parse_args()

    cfg, base, nc, names = load_cfg(args.data)
    print(f"nc={nc}, names={names}\n")

    splits_data = {}
    for split in ["train","val","test"]:
        rel = cfg.get(split)
        if rel is None: continue
        img_dir = base / rel / "images" if not rel.endswith("images") else base/rel
        lbl_dir = Path(str(img_dir).replace("images","labels"))
        if not lbl_dir.exists():
            print(f"labels/ not found for {split}: {lbl_dir}")
            continue
        counter = count_classes(lbl_dir, nc)
        splits_data[split] = counter
        n = sum(counter.values())
        print(f"{split}: {n} total boxes, {len(counter)} classes: "
              f"{dict(sorted(counter.items()))}")

    print_recommendations(splits_data, nc)
    plot_distribution(splits_data, names, nc)


if __name__ == "__main__":
    main()
