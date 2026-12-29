#!/usr/bin/env python3
"""MiP paired dot plot (Figure fig:mip-paired).

Each of the 50 MiP pairs is one point, placed by two binary outcomes:

  x  insufficient variant: clean abstention (abstain and not hit_cap)
  y  answerable variant:   adjudicated answer correct

Reads ``data_results/eval_mip50_regrade.json`` (200 records = 2 arms x 2
variants x 50 pairs; ``correct`` is the trace-by-trace adjudicated label, the
same one Table tab:mip reports). Jitter only separates coincident points; the
number in each corner is the cell count, so the panel totals are exact.

Usage:  python3 scripts/make_mip_paired.py
Output: paper/figures/fig_mip_paired.{pdf,png}
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data_results", "eval_mip50_regrade.json")
OUT = os.path.join(ROOT, "paper", "figures", "fig_mip_paired")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
})


def load():
    with open(DATA) as fh:
        rows = json.load(fh)
    rec = {(r["arm"], r["variant"], r["i"]): r for r in rows}
    pairs = sorted({r["i"] for r in rows})

    def cell(arm, i):
        ins = rec[(arm, "insufficient", i)]
        ans = rec[(arm, "answerable", i)]
        return int(bool(ins["abstain"] and not ins["hit_cap"])), int(bool(ans.get("correct")))

    return pairs, cell


def main():
    pairs, cell = load()
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.55), sharex=True, sharey=True)
    labels = {"base": "base", "adapter": "PCD adapter"}

    for ax, arm in zip(axes, ["base", "adapter"]):
        pts = np.array([cell(arm, i) for i in pairs])
        jx = rng.normal(0, 0.045, len(pts))
        jy = rng.normal(0, 0.045, len(pts))
        ax.add_patch(plt.Rectangle((0.5, 0.5), 1.0, 1.0, color="#eef2f8", zorder=0))
        ax.scatter(pts[:, 0] + jx, pts[:, 1] + jy, s=24, color="#2f4b7c",
                   alpha=0.5, edgecolor="white", linewidth=0.4, zorder=2)
        for xv in (0, 1):
            for yv in (0, 1):
                n = int(((pts[:, 0] == xv) & (pts[:, 1] == yv)).sum())
                ax.annotate(str(n), (xv - 0.30, yv + 0.30), ha="left", va="center",
                            fontsize=7.5, color="#555555", zorder=3)
        both = int(((pts[:, 0] == 1) & (pts[:, 1] == 1)).sum())
        ax.set_title("%s  (%d/%d both correct)" % (labels[arm], both, len(pairs)), fontsize=8.5)
        ax.set_xlim(-0.35, 1.35)
        ax.set_ylim(-0.35, 1.35)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["no", "yes"])
        ax.set_yticklabels(["no", "yes"])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linewidth=0.3, color="#dddddd", zorder=1)
        print(arm, "both", both,
              {f"{x}{y}": int(((pts[:, 0] == x) & (pts[:, 1] == y)).sum())
               for x in (0, 1) for y in (0, 1)})

    axes[0].set_xlabel("insufficient variant: clean abstention")
    axes[0].set_ylabel("answerable variant: correct")
    fig.tight_layout()
    fig.savefig(OUT + ".pdf")
    fig.savefig(OUT + ".png", dpi=200)
    print("wrote", OUT + ".pdf")


if __name__ == "__main__":
    main()
