#!/usr/bin/env python3
"""Cap sweep on the MiP 50-pair benchmark (Figure fig:cap-sweep).

Compares the 768-token and 2048-token budgets for base and adapter:

  clean  insufficient variant: abstain and not hit_cap
  capped insufficient variant: hit_cap

768 numbers come from ``data_results/eval_mip50_regrade.json`` (adjudicated
labels, Table tab:mip); 2048 numbers from the sharded run in
``data_results/eval_mip_cap2048_*.json``.

Usage:  python3 scripts/make_cap_sweep.py
Output: paper/figures/fig_cap_sweep.{pdf,png}
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "figures", "fig_cap_sweep")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
})


def counts(rows, arm):
    rec = {(r["variant"], r["i"]): r for r in rows if r["arm"] == arm}
    ins = [r for (v, _), r in rec.items() if v == "insufficient"]
    return (sum(1 for r in ins if r["abstain"] and not r["hit_cap"]),
            sum(1 for r in ins if r["hit_cap"]), len(ins))


def main():
    rows768 = json.load(open(os.path.join(ROOT, "data_results",
                                          "eval_mip50_regrade.json")))
    rows2048 = []
    for f in sorted(glob.glob(os.path.join(ROOT, "data_results",
                                           "eval_mip_cap2048_*.json"))):
        rows2048 += json.load(open(f))

    arms = ["base", "adapter"]
    labels = {"base": "base", "adapter": "PCD adapter"}
    data = {}
    for arm in arms:
        data[arm] = {768: counts(rows768, arm), 2048: counts(rows2048, arm)}
        print(arm, data[arm])

    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.3))
    x = np.arange(len(arms))
    w = 0.32
    for ax, (name, idx) in zip(axes, [("(a) clean abstention", 0),
                                      ("(b) hit-cap rate", 1)]):
        v768 = [100 * data[a][768][idx] / data[a][768][2] for a in arms]
        v2048 = [100 * data[a][2048][idx] / data[a][2048][2] for a in arms]
        b1 = ax.bar(x - w / 2, v768, w, label="768 tokens", color="#2f4b7c",
                    edgecolor="white", linewidth=0.5)
        b2 = ax.bar(x + w / 2, v2048, w, label="2048 tokens", color="#8fa8c8",
                    edgecolor="white", linewidth=0.5)
        for bars in (b1, b2):
            for r in bars:
                ax.annotate("%.0f" % r.get_height(),
                            (r.get_x() + r.get_width() / 2, r.get_height()),
                            ha="center", va="bottom", fontsize=7.5,
                            xytext=(0, 1.5), textcoords="offset points")
        ax.set_title(name, fontsize=9, pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels([labels[a] for a in arms], fontsize=8)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel("percentage of 50 pairs" if idx == 0 else "")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, fontsize=8, ncol=2,
               loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT + ".pdf")
    fig.savefig(OUT + ".png", dpi=200)
    print("wrote", OUT + ".pdf")


if __name__ == "__main__":
    main()
