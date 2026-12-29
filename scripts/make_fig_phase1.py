#!/usr/bin/env python3
"""Build the Phase-1 figure and LaTeX tables from train_log.jsonl files.

Usage:
  python scripts/make_fig_phase1.py                 # default arms
  python scripts/make_fig_phase1.py --arm 1024=runs/phase1_5step/train_log.jsonl \
                                    --arm 2048=runs/phase1_5step_2gpu/train_log.jsonl

Writes:
  paper/figures/phase1_stability.pdf  (and .png)
  paper/tables/phase1_steps_<arm>.tex

Re-run after each new step; nothing else needs editing.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

METRICS = [
    ("completion_entropy", "Completion-token entropy", None),
    ("hit_cap_rate", "Cap-hit rate", (0, 1)),
    ("repeat5_ratio", "5-gram repeat ratio", (0, 0.25)),
    ("mean_len", "Mean completion length", None),
]
MARKERS = ["o", "s", "^", "D"]


def load(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return sorted(rows, key=lambda r: r["step"])


def plot(arms, out_pdf):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.4), sharex=True)
    for i, (key, ylabel, ylim) in enumerate(METRICS):
        ax = axes[i // 2][i % 2]
        for j, (label, rows) in enumerate(arms):
            xs = [r["step"] for r in rows]
            ys = [r[key] for r in rows]
            ax.plot(xs, ys, marker=MARKERS[j % len(MARKERS)], ms=4,
                    lw=1.2, color=f"C{j}", label=label)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if ylim:
            ax.set_ylim(*ylim)
        if i >= 2:
            ax.set_xlabel("Step", fontsize=8)
    axes[0][0].legend(fontsize=7, frameon=False)
    for ax in axes.flat:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.4)
    fig.savefig(out_pdf)
    fig.savefig(out_pdf.replace(".pdf", ".png"), dpi=220)
    print("wrote", out_pdf)


def table(rows, out_tex, arm_name):
    lines = [
        r"\begin{tabular}{rrrrrrr}",
        r"\toprule",
        r"Step & Rev. KL & Entropy & Mean len & Cap-hit & Repeat$_5$ & Peak (GB) \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['step']} & {r['loss_reverse_kl']:.4f} & "
            f"{r['completion_entropy']:.3f} & {r['mean_len']:.1f} & "
            f"{100 * r['hit_cap_rate']:.1f}\\% & "
            f"{100 * r['repeat5_ratio']:.1f}\\% & {r['peak_gpu_gb']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    with open(out_tex, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", out_tex, f"({arm_name}, {len(rows)} steps)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", default=None,
                    help="LABEL=PATH; repeatable. Defaults to the 1024 arm.")
    ap.add_argument("--fig", default="paper/figures/phase1_stability.pdf")
    ap.add_argument("--tabledir", default="paper/tables")
    args = ap.parse_args()

    specs = args.arm or [
        "1024 (1 GPU)=runs/phase1_5step/train_log.jsonl",
        "2048 (2 GPU)=runs/phase1_5step_2gpu/train_log.jsonl",
    ]
    arms = []
    for spec in specs:
        label, path = spec.split("=", 1)
        if not os.path.exists(path):
            continue
        rows = load(path)
        if not rows:
            continue
        arms.append((label, rows))
        slug = "1024" if label.startswith("1024") else ("2048" if label.startswith("2048") else label)
        table(rows, os.path.join(args.tabledir, f"phase1_steps_{slug}.tex"), label)

    if not arms:
        raise SystemExit("no training logs found")
    os.makedirs(os.path.dirname(args.fig), exist_ok=True)
    plot(arms, args.fig)


if __name__ == "__main__":
    main()
