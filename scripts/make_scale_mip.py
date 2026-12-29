#!/usr/bin/env python3
"""MiP outcome decomposition at 1.4B (Figure fig:scale-mip).

Three arms (base, PCD 5 steps, PCD 120 steps) on a 25-pair subset of MiP,
greedy at depth 4 under the 768-token cap. Left panel: insufficient variants,
split into clean abstention / non-abstaining answer / cap. Right panel:
answerable variants, split into false abstention / correct answer / wrong
answer / cap.

Data: data_results/eval_mip_1b4_s[1-5].json (five-step arm) and
data_results/1b4_s120/eval_mip_1b4_s120_s[12].json (120-step arm); the base
rows of both runs agree.

Usage:  python3 scripts/make_scale_mip.py
Output: paper/figures/fig_scale_mip.{pdf,png}
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "figures", "fig_scale_mip")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 8,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
})


def load(patterns):
    rows = []
    for pat in patterns:
        for f in sorted(glob.glob(os.path.join(ROOT, pat))):
            rows += json.load(open(f))
    return rows


def split(rows, arm, variant):
    """Mutually exclusive cells: clean (abstain, no cap), cap, answer."""
    sub = [r for r in rows if r["arm"] == arm and r["variant"] == variant]
    out = {"n": len(sub), "abstain": 0, "clean": 0, "cap": 0,
           "correct": 0, "wrong": 0, "answer": 0}
    for r in sub:
        if r["hit_cap"]:
            out["cap"] += 1
        elif r["abstain"]:
            out["clean"] += 1
        else:
            out["answer"] += 1
            out["correct" if r.get("correct") else "wrong"] += 1
        out["abstain"] += int(r["abstain"])
    return out


def main():
    five = load(["data_results/eval_mip_1b4_s[1-5].json"])
    s120 = load(["data_results/1b4_s120/eval_mip_1b4_s120_s*.json"])

    arms = [("base", five, "base"), ("5-step", five, "adapter"),
            ("120-step", s120, "adapter")]
    ins = [split(rows, a, "insufficient") for _, rows, a in arms]
    ans = [split(rows, a, "answerable") for _, rows, a in arms]
    for name, i, a in zip([n for n, _, _ in arms], ins, ans):
        print(name, "insufficient", i, "answerable", a)
        assert i["clean"] + i["answer"] + i["cap"] == 25, (name, i)
        assert a["abstain"] + a["answer"] + a["cap"] == 25, (name, a)

    labels = [n for n, _, _ in arms]
    x = np.arange(len(arms))
    w = 0.55

    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.9), sharey=True)

    ax = axes[0]
    seg = [("clean", "clean abstention", "#2f4b7c"),
           ("answer", "answer", "#a9bcd4"),
           ("cap", "hit cap", "#9e9e9e")]
    bottom = np.zeros(len(arms))
    for key, lab, col in seg:
        vals = np.array([d[key] for d in ins], dtype=float)
        ax.bar(x, vals, w, bottom=bottom, label=lab, color=col,
               edgecolor="white", linewidth=0.6)
        for xi, (b, v) in enumerate(zip(bottom, vals)):
            if v >= 3:
                ax.text(xi, b + v / 2, "%d" % v, ha="center", va="center",
                        fontsize=7, color="white" if key == "clean" else "#222222")
        bottom += vals
    ax.set_title("(a) insufficient variants", fontsize=8, pad=5)

    ax = axes[1]
    seg = [("abstain", "false abstention", "#b2182b"),
           ("correct", "correct", "#2f4b7c"),
           ("wrong", "wrong", "#e8b04b"),
           ("cap", "hit cap", "#9e9e9e")]
    bottom = np.zeros(len(arms))
    for key, lab, col in seg:
        vals = np.array([d[key] for d in ans], dtype=float)
        ax.bar(x, vals, w, bottom=bottom, label=lab, color=col,
               edgecolor="white", linewidth=0.6)
        for xi, (b, v) in enumerate(zip(bottom, vals)):
            if v >= 3:
                ax.text(xi, b + v / 2, "%d" % v, ha="center", va="center",
                        fontsize=7, color="white" if key in ("abstain", "correct") else "#222222")
        bottom += vals
    ax.set_title("(b) answerable variants", fontsize=8, pad=5)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylim(0, 25)
        ax.set_yticks([0, 5, 10, 15, 20, 25])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        h, n = ax.get_legend_handles_labels()
        ax.legend(h, n, frameon=False, fontsize=6.8, loc="upper center",
                  bbox_to_anchor=(0.5, -0.13), ncol=2, handlelength=1.4,
                  columnspacing=1.0)
    axes[0].set_ylabel("items (of 25)")
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(OUT + ".pdf")
    fig.savefig(OUT + ".png", dpi=220)
    print("wrote", OUT + ".pdf")


if __name__ == "__main__":
    main()
