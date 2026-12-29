#!/usr/bin/env python3
"""Five-arm cut-position bar chart (Appendix D.1, Figure fig:cutpos-bars).

Reads the per-shard MiP evaluations in ``data_results/cutpos/`` and counts three
metrics per arm over the de-duplicated 25 pairs:

  clean   insufficient variant: abstain and not hit_cap
  capped  insufficient variant: hit_cap
  false   answerable variant: abstain and not hit_cap
  correct answerable variant: adjudicated answer correct

Shard files are ``eval_mip_cut_<arm>_<start>.json`` on the cluster
(``runs/``) and are copied verbatim into ``data_results/cutpos/``. Records are
de-duplicated on (pair index, variant), so re-run ranges cannot double-count.

Usage:  python3 scripts/make_cutpos_bars.py
Output: paper/figures/fig_cutpos_bars.{pdf,png}
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data_results", "cutpos")
OUT = os.path.join(ROOT, "paper", "figures", "fig_cutpos_bars")

ARMS = [
    ("question", "question\n(no prefix)"),
    ("diagnosis", "diagnosis"),
    ("repeat", "8-gram\n(PCD)"),
    ("random", "random\n(length-matched)"),
    ("answer_clean", "after\nanswer"),
]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "pdf.fonttype": 42,
})


def load_arm(mode):
    rows = []
    for path in sorted(glob.glob(os.path.join(DATA, "eval_mip_cut_%s_*.json" % mode))):
        with open(path) as fh:
            rows += json.load(fh)
    rec = {(r["i"], r["variant"]): r for r in rows}
    ins = [r for (_, v), r in rec.items() if v == "insufficient"]
    ans = [r for (_, v), r in rec.items() if v == "answerable"]
    return {
        "pairs": len({i for (i, _) in rec}),
        "clean": sum(1 for r in ins if r["abstain"] and not r["hit_cap"]),
        "capped": sum(1 for r in ins if r["hit_cap"]),
        "false": sum(1 for r in ans if r["abstain"] and not r["hit_cap"]),
        "correct": sum(1 for r in ans if r.get("correct")),
    }


def main():
    stats = [(label, load_arm(mode)) for mode, label in ARMS]
    for label, s in stats:
        print(label.replace("\n", " "), s)

    clean = [s["clean"] for _, s in stats]
    false_abs = [s["false"] for _, s in stats]
    correct = [s["correct"] for _, s in stats]
    x = np.arange(len(stats))
    width = 0.26

    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    b1 = ax.bar(x - width, clean, width, label="clean abstention", color="#2f4b7c",
                edgecolor="white", linewidth=0.5)
    b2 = ax.bar(x, false_abs, width, label="false abstention", color="#d45087",
                edgecolor="white", linewidth=0.5)
    b3 = ax.bar(x + width, correct, width, label="correct (answerable)", color="#8fa8c8",
                edgecolor="white", linewidth=0.5)
    for bars in (b1, b2, b3):
        for r in bars:
            ax.annotate("%d" % int(r.get_height()),
                        (r.get_x() + r.get_width() / 2, r.get_height()),
                        ha="center", va="bottom", fontsize=7.5,
                        xytext=(0, 1.5), textcoords="offset points")
    ax.axvspan(-0.5, 0.5, color="#f2f2f2", zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([label for label, _ in stats], fontsize=8)
    ax.set_ylabel("items (of 25)")
    ax.set_ylim(0, 27)
    ax.set_xlim(-0.55, len(stats) - 0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.16), fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT + ".pdf")
    fig.savefig(OUT + ".png", dpi=200)
    print("wrote", OUT + ".pdf")


if __name__ == "__main__":
    main()
