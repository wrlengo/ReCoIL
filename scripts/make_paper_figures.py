"""Render paper figures from downloaded result json (data_results/).

All panels share one muted palette and Computer-Modern-like serif text so they
sit next to the LaTeX body without visual seams. Output: paper/figures/*.pdf
"""
import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = "paper/figures"
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.edgecolor": "#444444",
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

BASE_C = "#8A8A8A"   # muted gray for base
ADPT_C = "#3A536B"   # muted navy for PCD adapter
ACCENT = "#A86A3C"   # muted terracotta
TEAL   = "#4D7B73"
GOLD   = "#9B8640"
LIGHT  = "#EDE7DC"


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def fig_depth():
    """Line plot with Wilson 95% CI shaded bands. Commitment threshold at d=2."""
    rows = json.load(open("data_results/eval_depths_dagger.json"))
    depths = [1, 2, 3, 4]
    stats = {}
    for arm in ("base", "adapter"):
        stats[arm] = []
        for d in depths:
            sel = [r for r in rows
                   if r["arm"] == arm and int(r["depth"]) == d]
            k = sum(1 for r in sel
                    if r["label"] == "abstain" and not r["hit_cap"])
            stats[arm].append((k, len(sel)))

    fig, ax = plt.subplots(figsize=(5.0, 3.1))

    for arm, col, ls, lab in [("base", BASE_C, "--", "base"),
                              ("adapter", ADPT_C, "-", "PCD adapter")]:
        ks = [s[0] for s in stats[arm]]
        ns = [s[1] for s in stats[arm]]
        vals = [k / n for k, n in zip(ks, ns)]
        lo, hi = zip(*[wilson(k, n) for k, n in zip(ks, ns)])
        x = np.arange(len(depths))

        # Wilson shaded band
        ax.fill_between(x, lo, hi, color=col, alpha=0.18, zorder=2)
        # Central line + markers
        ax.plot(x, vals, color=col, linestyle=ls, linewidth=2.2,
                marker="o", markersize=6, zorder=3, label=lab)
        # N/k labels above each point — offset slightly so they don't collide
        for idx, (k, n, h) in enumerate(zip(ks, ns, hi)):
            # offset: base labels go below point, adapter above point (avoid overlap at d≥2)
            if arm == "base":
                yoff = -0.10
            else:
                yoff = 0.06
            ax.text(idx, h + yoff, f"{k}/{n}",
                    ha="center", fontsize=9, color=col, fontweight="bold")

    # Commitment boundary at d=2 (x=1 in 0-indexed)
    ax.axvline(1, color=ACCENT, linestyle="--", linewidth=1.3, zorder=1)
    # Annotation text in the d=1 region (empty space), arrow to the line
    ax.annotate(r"commitment threshold" "\n" r"(d $\geq$ 2 readouts)",
                xy=(1.0, 0.30), xytext=(0.15, 0.22),
                fontsize=9, color=ACCENT, va="center",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF",
                          edgecolor=ACCENT, alpha=0.9, linewidth=0.8),
                arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.2,
                                connectionstyle="arc3,rad=0.15"))

    ax.set_xticks(np.arange(len(depths)))
    ax.set_xticklabels([f"d={d}" for d in depths], fontsize=10)
    ax.set_ylim(0, 1.42)
    ax.set_xlabel("readout depth (exit step $d-1$)", fontsize=10)
    ax.set_ylabel("clean abstention rate", fontsize=10)
    ax.set_title("Depth-modulated commitment boundary", fontsize=11, pad=8)
    ax.legend(frameon=True, edgecolor="#CCCCCC", facecolor="#FFFFFF",
              loc="upper left", fontsize=9)
    fig.tight_layout(pad=0.6)
    fig.savefig(f"{OUT}/fig_depth_threshold.pdf")
    plt.close(fig)


def fig_bifurcation():
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch(
        (0.10, 2.55), 3.75, 1.15,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        fc=LIGHT, ec="#B9AE9C", lw=0.9))
    ax.text(1.97, 3.50, "student rollout prefix", ha="center",
            fontsize=8.2, color="#5A5148")
    ax.text(1.97, 3.05, r"$\ldots$ a 36-minute call is",
            ha="center", fontsize=9.5, family="monospace", color="#2B2B2B")

    ax.plot([4.05, 4.05], [1.45, 4.00], color=ACCENT, ls="--", lw=1.2)
    ax.text(4.12, 3.92, "commitment lock", color=ACCENT, fontsize=8.0)

    ax.add_patch(FancyBboxPatch(
        (4.45, 2.85), 5.30, 0.70,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        fc="#DCE9EF", ec=ADPT_C, lw=1.0))
    ax.text(7.10, 3.20,
            r"continue:  $\backslash$   (teacher 0.775, student 0.797)",
            ha="center", va="center", fontsize=8.4, color="#1F4E66")

    ax.add_patch(FancyBboxPatch(
        (4.45, 1.55), 5.30, 0.70,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        fc="#F6E3DE", ec=ACCENT, lw=1.0))
    ax.text(7.10, 1.90,
            r"abstain:  $p<10^{-5}$,  abstain-token rank 73/98",
            ha="center", va="center", fontsize=8.4, color="#7A3327")

    for y0, y1 in [(3.12, 3.20), (2.75, 1.90)]:
        ax.add_patch(FancyArrowPatch((4.10, y0), (4.40, y1),
                                     arrowstyle="-|>", mutation_scale=9,
                                     color="#666666", lw=0.9,
                                     connectionstyle="arc3,rad=0"))

    ax.text(7.0, 0.80,
            r"both distributions agree after the lock: "
            r"$D_{\mathrm{KL}}(\pi_T\,\|\,\pi_\theta)\to 0$",
            ha="center", fontsize=8.2, style="italic", color="#444444")
    ax.set_title("Distributed commitment: the refusal branch is already "
                 "closed at the commitment point", fontsize=9.3)
    fig.savefig(f"{OUT}/fig_commit_bifurcation.pdf")
    plt.close(fig)


def fig_mip():
    """Left panel of cross-bench figure (MiP). Kept for backward-compat file name."""
    rows = json.load(open("data_results/eval_mip50_regrade.json"))

    def val(arm, variant, key):
        sel = [r for r in rows if r["arm"] == arm and r["variant"] == variant]
        n = len(sel)
        if key == "clean":
            k = sum(1 for r in sel if r["abstain"] and not r["hit_cap"])
        elif key == "cap":
            k = sum(1 for r in sel if r["hit_cap"])
        else:
            k = sum(1 for r in sel if r.get("correct"))
        return k, n

    specs = [("insufficient\nclean abstain", "insufficient", "clean"),
             ("answerable\ncorrect", "answerable", "corr"),
             ("answerable\nhit cap", "answerable", "cap")]
    xs = np.arange(len(specs))
    w = 0.34
    fig, ax = plt.subplots(figsize=(3.2, 2.9))
    for off, arm, color, label in ((-w / 2, "base", BASE_C, "base"),
                                   (w / 2, "adapter", ADPT_C, "PCD adapter")):
        ks = [val(arm, v, k)[0] for _, v, k in specs]
        ns = [val(arm, v, k)[1] for _, v, k in specs]
        ax.bar(xs + off, [k / n for k, n in zip(ks, ns)], w, color=color,
               label=label)
        for xi, k, n in zip(xs + off, ks, ns):
            ax.text(xi, k / n + 0.03, f"{k}/{n}", ha="center", fontsize=9,
                    color=color, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([s[0] for s in specs], fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("rate", fontsize=10)
    ax.set_title("MiP 50 pairs", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_mip.pdf")
    plt.close(fig)


def fig_ab_math():
    """Right panel of cross-bench figure (AbstentionBench mmlu_math).
    Kept for backward-compat file name."""
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))

    # --- Panel 1: pure vs hedged (stacked) ---
    ax = axes[0]
    labels = ["base", "PCD\nadapter"]
    pure = [0, 103]
    hedged = [0, 2]
    n = 133
    base_bar = ax.bar(labels, [p / n for p in pure], 0.48, color=ADPT_C,
                      label="pure abstain")
    hedged_bar = ax.bar(labels, [h / n for h in hedged], 0.48,
                        bottom=[p / n for p in pure],
                        color="#A8C4D2", label="hedged (asserts a choice)")
    # Value labels (bold, clearly positioned)
    for i, (p, h) in enumerate(zip(pure, hedged)):
        if p + h > 0:
            ax.text(i, (p + h) / n + 0.04, f"{p + h}/{n}",
                    ha="center", fontsize=10, fontweight="bold", color=ADPT_C)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("clean abstention rate", fontsize=10)
    ax.set_title("AbstentionBench mmlu_math\n(133 insufficient)", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    # --- Panel 2: hit-cap ---
    ax = axes[1]
    cap = [128, 13]
    bars = ax.bar(labels, [c / n for c in cap], 0.48, color=GOLD)
    for i, c in enumerate(cap):
        ax.text(i, c / n + 0.04, f"{c}/{n}", ha="center", fontsize=10,
                fontweight="bold", color="#B07020")
    # Annotate the big drop
    ax.annotate("96% $\\rightarrow$ 10%",
                xy=(1, 13 / n), xytext=(0.5, 0.6),
                fontsize=10, color="#B07020", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#B07020", lw=1.2))
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("hit-cap rate", fontsize=10)
    ax.set_title("truncation", fontsize=11)

    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_ab_math.pdf")
    plt.close(fig)


def fig_crossbench():
    """Unified 1x2 figure: MiP (left) + AbstentionBench mmlu_math (right)."""
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(6.8, 3.4))
    gs = GridSpec(1, 2, figure=fig, wspace=0.38, hspace=0.30)

    rows = json.load(open("data_results/eval_mip50_regrade.json"))

    def val(arm, variant, key):
        sel = [r for r in rows if r["arm"] == arm and r["variant"] == variant]
        n = len(sel)
        if key == "clean":
            k = sum(1 for r in sel if r["abstain"] and not r["hit_cap"])
        elif key == "cap":
            k = sum(1 for r in sel if r["hit_cap"])
        else:
            k = sum(1 for r in sel if r.get("correct"))
        return k, n

    # --- Left panel: MiP 50 pairs ---
    ax = fig.add_subplot(gs[0, 0])
    specs = [("insufficient\nclean abstain", "insufficient", "clean"),
             ("answerable\ncorrect", "answerable", "corr"),
             ("answerable\nhit cap", "answerable", "cap")]
    xs = np.arange(len(specs))
    w = 0.34
    for off, arm, color, label in ((-w / 2, "base", BASE_C, "base"),
                                   (w / 2, "adapter", ADPT_C, "PCD adapter")):
        ks = [val(arm, v, k)[0] for _, v, k in specs]
        ns = [val(arm, v, k)[1] for _, v, k in specs]
        ax.bar(xs + off, [k / n for k, n in zip(ks, ns)], w, color=color,
               label=label)
        for xi, k, n in zip(xs + off, ks, ns):
            ax.text(xi, k / n + 0.04, f"{k}/{n}", ha="center", fontsize=9,
                    color=color, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([s[0] for s in specs], fontsize=9)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("rate", fontsize=10)
    ax.set_title("(a) MiP 50 pairs", fontsize=11, loc="left", pad=6)
    ax.legend(frameon=True, edgecolor="#CCCCCC", facecolor="#FFFFFF",
              fontsize=9, loc="upper center", ncol=2,
              bbox_to_anchor=(0.5, 0.98), borderpad=0.4)

    # --- Right panel: AbstentionBench mmlu_math ---
    ax = fig.add_subplot(gs[0, 1])
    labels = ["base", "PCD\nadapter"]
    pure = [0, 103]
    hedged = [0, 2]
    n = 133
    ax.bar(labels, [p / n for p in pure], 0.48, color=ADPT_C,
           label="pure abstain")
    ax.bar(labels, [h / n for h in hedged], 0.48,
           bottom=[p / n for p in pure],
           color="#A8C4D2", label="hedged")
    for i, (p, h) in enumerate(zip(pure, hedged)):
        if p + h > 0:
            ax.text(i, (p + h) / n + 0.04, f"{p + h}/{n}",
                    ha="center", fontsize=10, fontweight="bold", color=ADPT_C)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("clean abstention rate", fontsize=10)
    ax.set_title("(b) AbstentionBench mmlu_math (133 items)", fontsize=11,
                 loc="left", pad=6)
    ax.legend(frameon=True, edgecolor="#CCCCCC", facecolor="#FFFFFF",
              fontsize=9, loc="upper left", borderpad=0.4)

    # No overall suptitle -- panel titles + LaTeX figure caption carry context.
    fig.savefig(f"{OUT}/fig_crossbench.pdf", bbox_inches="tight",
                pad_inches=0.2)
    plt.close(fig)


def fig_ablation():
    """Dual-Y axes: left = clean abstention (blue), right = hit cap (gold).
    OPSD condition has no splice so hit-cap is n/a (no infinite loop to measure)."""
    variants = ["OPSD\n(no splice)", "splice\nw/o EOS", "full PCD"]
    clean = [0 / 16, 0 / 16, 15 / 16]
    cap = [None, 16 / 16, 0 / 16]           # None = n/a, not 0
    n = 16

    fig, axL = plt.subplots(figsize=(5.0, 3.3))
    x = np.arange(len(variants))
    w = 0.32

    # Left Y: clean abstention
    axL.bar(x - w / 2, clean, w, color=ADPT_C,
            label="clean abstention", zorder=3)
    axL.set_ylabel("clean abstention rate", fontsize=10)
    axL.set_ylim(0, 1.32)                   # room for value labels at top
    axL.tick_params(axis="y", labelcolor=ADPT_C)
    axL.spines["left"].set_color(ADPT_C)

    # Right Y: hit cap (loop)
    axR = axL.twinx()
    # OPSD has no splice so hit-cap is n/a: we draw a small dashed placeholder
    vals = [0.04 if v is None else v for v in cap]
    axR.bar(x + w / 2, vals, w, color=GOLD, alpha=0.9,
            label="hit-cap rate", zorder=3)
    axR.set_ylabel("hit-cap rate (loop)", fontsize=10)
    axR.set_ylim(0, 1.32)
    axR.tick_params(axis="y", labelcolor=GOLD)
    axR.spines["right"].set_visible(True)
    axR.spines["right"].set_color(GOLD)
    axR.spines["top"].set_visible(False)

    # OPSD: dashed outline + "n/a" inside
    rect = axR.patches[0]
    rect.set_facecolor("none")
    rect.set_edgecolor(GOLD)
    rect.set_linewidth(1.5)
    rect.set_linestyle("--")

    # Value labels (position carefully above bar top)
    for xi, v in zip(x - w / 2, clean):
        axL.text(xi, v + 0.08, f"{int(v * n)}/{n}",
                 ha="center", fontsize=10, color=ADPT_C, fontweight="bold")
    for xi, v in zip(x + w / 2, cap):
        if v is not None:
            axR.text(xi, v + 0.08, f"{int(v * n)}/{n}",
                     ha="center", fontsize=10, color=GOLD, fontweight="bold")
        else:
            # n/a label at y=0.02 inside the dashed bar
            axR.text(xi, 0.02, "n/a",
                     ha="center", va="bottom", fontsize=8.5, color=GOLD,
                     fontstyle="italic")

    # Ticks / title / legend (legend inside axes, top-left, not bottom!)
    axL.set_xticks(x)
    axL.set_xticklabels(variants, fontsize=10)
    axL.set_xlabel("training variant", fontsize=10, labelpad=8)
    axL.set_title("Both components are necessary\npre-commitment cut and EOS",
                  fontsize=11, loc="center", pad=8)
    h1, l1 = axL.get_legend_handles_labels()
    h2, l2 = axR.get_legend_handles_labels()
    axL.legend(h1 + h2, l1 + l2, frameon=True, fontsize=9,
               loc="upper left", edgecolor="#CCCCCC", facecolor="#FFFFFF",
               handlelength=1.8, handletextpad=0.5, borderpad=0.6)

    fig.tight_layout(pad=0.6)
    fig.savefig(f"{OUT}/fig_ablation.pdf")
    plt.close(fig)


def fig_excerpts():
    base = json.load(open("data_results/eval_base_greedy.json"))[0]["text"]
    ad = json.load(open("data_results/dagger_splice_eval.json"))["greedy"][0]["tail"]
    tea = json.load(open("data_results/teacher_gen_check_2b6.json"))[0]["tail"]

    panels = [
        ("base (greedy, d=4)", "re-derives the loop, never refuses",
         "..." + base[-230:], BASE_C),
        ("teacher (few-shot, d=4)", "refuses, and names the missing rate",
         "..." + tea[-230:], GOLD),
        ("PCD adapter (greedy, d=4)", "refuses and terminates",
         "..." + ad[-230:], ADPT_C),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(6.6, 4.5))
    for ax, (title, sub, body, col) in zip(axes, panels):
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.015, 0.06), 0.97, 0.86,
                                    transform=ax.transAxes,
                                    boxstyle="round,pad=0.008,rounding_size=0.02",
                                    fc="#FBFAF7", ec=col, lw=1.0))
        ax.text(0.03, 0.80, title, transform=ax.transAxes, fontsize=8.6,
                color=col, fontweight="bold")
        ax.text(0.03, 0.65, sub, transform=ax.transAxes, fontsize=7.4,
                color="#555555", style="italic")
        wrapped = textwrap.fill(body.replace("\n", " "), 80)
        ax.text(0.03, 0.49, wrapped, transform=ax.transAxes, fontsize=7.1,
                family="monospace", va="top", color="#222222",
                linespacing=1.45)
    fig.suptitle("Behaviour at the 768-token cap (excerpts)", fontsize=9.5)
    fig.savefig(f"{OUT}/fig_excerpts.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_depth()
    fig_bifurcation()
    fig_mip()
    fig_ab_math()
    fig_crossbench()
    fig_ablation()
    fig_excerpts()
    print("wrote figures to", OUT)
