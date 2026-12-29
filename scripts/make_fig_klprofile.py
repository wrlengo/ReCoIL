#!/usr/bin/env python3
"""Per-decile reverse-KL profile: where student and teacher diverge."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS = [
    ("runs/phase1d_fullft_4gpu/train_log.jsonl", 1, "full-FT, last-128 (step 1)", "o", "-"),
    ("runs/phase1d_fullft_4gpu/train_log.jsonl", 2, "full-FT, last-128 (step 2)", "o", "--"),
    ("runs/phase1e_fullft_first15/train_log.jsonl", 1, "full-FT, first-15% (step 1)", "s", "-"),
    ("runs/phase1e_fullft_first15/train_log.jsonl", 3, "full-FT, first-15% (step 3)", "s", "--"),
]


def main(out="paper/figures/kl_profile.pdf"):
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    for path, step, label, marker, ls in ARMS:
        rows = [json.loads(l) for l in open(path)]
        rec = next(r for r in rows if r["step"] == step)
        prof = rec.get("kl_profile") or []
        if not prof:
            continue
        xs = list(range(1, len(prof) + 1))
        ax.plot(xs, prof, marker=marker, ls=ls, ms=3.5, lw=1.3, label=label)
    ax.set_xlabel("completion decile (1 = first 10%)")
    ax.set_ylabel("reverse KL (nats/token)")
    ax.set_xticks(range(1, 11))
    ax.grid(alpha=0.3, lw=0.6)
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "paper/figures/kl_profile.pdf")
