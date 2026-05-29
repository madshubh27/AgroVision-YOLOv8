"""
generate_report.py
─────────────────────────────────────────────────────────────
Auto-generate the full evaluation report in IEEE-style Markdown.

Reads:
  • results/evaluation_summary.csv
  • experiments/robustness/*/robustness_report.json
  • benchmarks/*.json

Produces:
  • paper/EVALUATION_REPORT.md  (IEEE table format)
  • paper/tables/results_table.tex   (LaTeX)
  • paper/tables/robustness_table.tex

Usage
─────
  python scripts/generate_report.py
  python scripts/generate_report.py --latex   # Also write .tex tables
  python scripts/generate_report.py --open    # Open markdown in VS Code

Author  : Your Name
Project : Plant Disease YOLOv8
"""

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ── Helpers ───────────────────────────────────────────────────

def _load_eval_csv() -> list:
    p = ROOT / "results" / "evaluation_summary.csv"
    if not p.exists():
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def _load_robustness() -> dict:
    """Return {exp_name: {condition: mAP50}}."""
    rob_dir = ROOT / "experiments" / "robustness"
    out = {}
    if not rob_dir.exists():
        return out
    for jf in sorted(rob_dir.glob("*/robustness_report.json")):
        try:
            with open(jf) as f:
                r = json.load(f)
            exp = r.get("experiment", jf.parent.name)
            out[exp] = {c["condition"]: c.get("mAP50") for c in r.get("conditions", [])}
        except Exception:
            pass
    return out


def _load_benchmarks() -> dict:
    """Return {exp_name: {fps, mean_ms, file_mb}}."""
    bench_dir = ROOT / "benchmarks"
    out = {}
    if not bench_dir.exists():
        return out
    for jf in bench_dir.glob("*.json"):
        try:
            with open(jf) as f:
                r = json.load(f)
            exp = r.get("experiment", jf.stem)
            lat = r.get("latency", {})
            inf = r.get("model_info", {})
            out[exp] = {
                "fps":     lat.get("fps"),
                "mean_ms": lat.get("mean_ms"),
                "file_mb": inf.get("file_mb"),
            }
        except Exception:
            pass
    return out


def _fmt(v, digits=4):
    if v is None: return "—"
    try: return f"{float(v):.{digits}f}"
    except: return str(v)

CONDITIONS = [
    "clean","gaussian_blur","motion_blur","gaussian_noise",
    "low_light","shadow","rotation","occlusion","complex_bg",
]
COND_LABELS = {
    "clean":"Clean","gaussian_blur":"G-Blur","motion_blur":"M-Blur",
    "gaussian_noise":"Noise","low_light":"Low-Light","shadow":"Shadow",
    "rotation":"Rotate","occlusion":"Occlude","complex_bg":"Complex BG",
}

# ════════════════════════════════════════════════════════════
# MARKDOWN REPORT
# ════════════════════════════════════════════════════════════

def write_markdown_report(
    eval_rows: list,
    rob_data:  dict,
    bench:     dict,
    out_path:  Path,
) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# Evaluation Report",
        f"\n*Generated: {ts}*  ",
        "*Project: Enhancing YOLOv8 Plant Disease Detection*\n",
        "---\n",

        "## TABLE I — Quantitative Results on Clean Test Set\n",
        "| Model | Precision | Recall | F1 | mAP@50 | mAP@50-95 | ms/img |",
        "|---|---|---|---|---|---|---|",
    ]

    for r in eval_rows:
        exp = r.get("experiment","?")
        b   = bench.get(exp, {})
        ms  = _fmt(r.get("mean_ms") or b.get("mean_ms"), 1)
        lines.append(
            f"| {exp} "
            f"| {_fmt(r.get('precision'))} "
            f"| {_fmt(r.get('recall'))} "
            f"| {_fmt(r.get('f1_score') or r.get('f1'))} "
            f"| **{_fmt(r.get('mAP50') or r.get('map50'))}** "
            f"| {_fmt(r.get('mAP50_95') or r.get('map50_95'))} "
            f"| {ms} |"
        )

    lines += [
        "\n*Bold = primary metric. All values on held-out test set.*\n",
        "---\n",
        "## TABLE II — Robustness Analysis (mAP@50 per Condition)\n",
    ]

    # Robustness table header
    cond_list = [c for c in CONDITIONS if c != "clean"]
    exps = list(rob_data.keys())
    if exps:
        header = "| Condition | " + " | ".join(exps) + " | Δ (Aug−Base) |"
        sep    = "|" + "---|" * (len(exps) + 2)
        lines += [header, sep]
        for cond in ["clean"] + cond_list:
            vals = [_fmt(rob_data[e].get(cond)) for e in exps]
            # Compute delta if we have baseline and augmented
            delta = "—"
            if len(exps) >= 2:
                v0 = rob_data[exps[0]].get(cond)
                v1 = rob_data[exps[1]].get(cond)
                if v0 is not None and v1 is not None:
                    d = float(v1) - float(v0)
                    sign = "+" if d >= 0 else ""
                    delta = f"{sign}{d:.4f}"
            lines.append(
                f"| {COND_LABELS.get(cond, cond)} | "
                + " | ".join(vals)
                + f" | {delta} |"
            )

    lines += [
        "\n---\n",
        "## TABLE III — Speed Benchmark\n",
        "| Model | Size (MB) | FPS | Mean (ms) |",
        "|---|---|---|---|",
    ]
    for exp, b in bench.items():
        lines.append(
            f"| {exp} "
            f"| {_fmt(b.get('file_mb'), 1)} "
            f"| {_fmt(b.get('fps'), 1)} "
            f"| {_fmt(b.get('mean_ms'), 1)} |"
        )

    lines += [
        "\n---\n",
        "## Figure Captions\n",
        "**Fig. 1.** mAP@50 comparison across four experimental configurations.",
        "  YOLOv8n and YOLOv8s trained on clean (baseline) and augmented datasets.\n",
        "**Fig. 2.** Robustness heatmap showing mAP@50 per degradation condition.",
        "  Rows: model variants. Columns: degradation type. Green = high performance.\n",
        "**Fig. 3.** Radar chart comparing precision, recall, F1, and mAP@50.",
        "  Each polygon represents one experimental configuration.\n",
        "**Fig. 4.** Speed-accuracy tradeoff scatter plot.",
        "  X-axis: inference latency (ms). Y-axis: mAP@50. Ideal: top-left.\n",
        "**Fig. 5.** Sample predictions under degraded conditions.",
        "  Left: clean. Right: augmented model on noisy/shadowed images.\n",
        "---\n",
        "## Citation\n",
        "```bibtex\n@article{yourname2026plant,\n"
        "  title   = {Enhancing {YOLOv8} Plant Disease Detection Under "
        "Real-World Agricultural Conditions},\n"
        "  author  = {Your Name},\n"
        "  journal = {IEEE Access},\n"
        "  year    = {2026},\n"
        "  volume  = {},\n"
        "  pages   = {},\n"
        "  doi     = {}\n"
        "}\n```",
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
    print(f"Report → {out_path}")


# ════════════════════════════════════════════════════════════
# LATEX TABLES
# ════════════════════════════════════════════════════════════

def write_latex_table(eval_rows: list, out_path: Path) -> None:
    """Write IEEE-style LaTeX results table."""
    lines = [
        r"\begin{table}[!t]",
        r"\renewcommand{\arraystretch}{1.3}",
        r"\caption{Performance Comparison on Plant Disease Test Set}",
        r"\label{tab:results}",
        r"\centering",
        r"\begin{tabular}{l c c c c c r}",
        r"\hline",
        r"\bfseries Model & \bfseries P & \bfseries R & \bfseries F1 "
        r"& \bfseries mAP@50 & \bfseries mAP@50-95 & \bfseries ms/img \\",
        r"\hline",
    ]
    for r in eval_rows:
        exp = r.get("experiment","?").replace("_","\\_")
        lines.append(
            f"{exp} & "
            f"{_fmt(r.get('precision'))} & "
            f"{_fmt(r.get('recall'))} & "
            f"{_fmt(r.get('f1_score') or r.get('f1'))} & "
            f"\\textbf{{{_fmt(r.get('mAP50') or r.get('map50'))}}} & "
            f"{_fmt(r.get('mAP50_95') or r.get('map50_95'))} & "
            f"{_fmt(r.get('mean_ms'), 1)} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
    print(f"LaTeX table → {out_path}")


# ════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="Generate evaluation report.")
    p.add_argument("--latex", action="store_true", help="Also write .tex tables")
    p.add_argument("--open",  action="store_true", help="Open report in editor")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    eval_rows = _load_eval_csv()
    rob_data  = _load_robustness()
    bench     = _load_benchmarks()

    out_md = ROOT / "paper" / "EVALUATION_REPORT.md"
    write_markdown_report(eval_rows, rob_data, bench, out_md)

    if args.latex:
        write_latex_table(eval_rows, ROOT / "paper" / "tables" / "results_table.tex")

    if args.open:
        subprocess.Popen(["code", str(out_md)])

    print("\nDone. Next: fill in numerical results and add figure image paths.")
