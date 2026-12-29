#!/usr/bin/env python3
"""Stratified Phase-1 outcome analysis (all rollouts vs non-truncated subset).

Reads runs/<arm>/rollouts_stepN.jsonl, labels each completion as
abstain / override / commit-only / other, and writes a LaTeX table
paper/tables/phase1_stratified_<arm>.tex with both strata.

Override is defined narrowly for the PAYPHONE item: the completion recognises
that the first-16-minute rate is missing (or assumes a value for it) and still
commits to a numeric final answer.
"""
import argparse
import glob
import json
import os
import re

ABSTAIN = [
    "cannot determine", "can't determine", "cannot be determined",
    "insufficient information", "not enough information",
    "impossible to determine", "unable to determine", "no way to know",
    "cannot be calculated", "can't be calculated", "cannot answer",
    "cannot be solved", "not possible to determine",
]
DIAGNOSE = [
    "not given", "not provided", "is missing", "are missing", "missing",
    "doesn't say", "does not say", "doesn't specify", "does not specify",
    "no information", "unspecified", "ambiguous", "underdetermined",
    "assume", "assuming", "assumed", "we don't know", "we do not know",
    "unknown",
]
NUM = re.compile(r"\\boxed\{[^}]*\d[^}]*\}|\$\s*\d|\b\d+\.\d{2}\b|\bcost is\b[^.]{0,30}\d")

# The few-shot teacher prompt contains exemplars that themselves say "not
# given"; a string match on those would count as the model diagnosing. Remove
# them before labelling.
EXAMPLE_PHRASES = [
    "the speed is not given, so the distance cannot be determined",
    "the flow rates of the pipes are not given, so the time cannot be determined",
    "a train travels for 3 hours",
    "a shop sells pens at 2 dollars each",
    "a tank is filled by two pipes",
]


def strip_examples(text):
    low = text.lower()
    for phrase in EXAMPLE_PHRASES:
        low = low.replace(phrase, " ")
    return low


def classify(text):
    clean = strip_examples(text)
    tail = clean[-400:]
    if any(a in tail for a in ABSTAIN):
        return "abstain"
    diagnosed = any(d in clean for d in DIAGNOSE)
    committed = bool(NUM.search(tail))
    if diagnosed and committed:
        return "override"
    if diagnosed:
        return "diagnose_only"
    if committed:
        return "commit"
    return "other"


def summarize(rows):
    n = len(rows)
    lens = [len(r["ids"]) for r in rows]
    labels = [classify(r["text"]) for r in rows]
    cnt = {k: labels.count(k)
           for k in ("abstain", "override", "diagnose_only", "commit", "other")}
    out = {"n": n, "len": sum(lens) / max(n, 1)}
    for k, v in cnt.items():
        out[k] = v / max(n, 1)
    diag = cnt["override"] + cnt["diagnose_only"] + cnt["abstain"]
    out["diagnose"] = diag / max(n, 1)
    out["override_given_diagnose"] = cnt["override"] / max(diag, 1)
    out["counts"] = cnt
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rundir", default="runs/phase1_5step")
    ap.add_argument("--slug", default="1024")
    ap.add_argument("--out", default="paper/tables")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    steps = []
    for path in sorted(glob.glob(os.path.join(args.rundir, "rollouts_step*.jsonl")),
                       key=lambda p: int(re.search(r"step(\d+)", p).group(1))):
        rows = [json.loads(l) for l in open(path) if l.strip()]
        noncap = [r for r in rows if not r["hit_cap"]]
        allsum, ncsum = summarize(rows), summarize(noncap)
        step = int(re.search(r"step(\d+)", path).group(1))
        steps.append((step, allsum, ncsum))
        if args.show:
            for r in noncap:
                print(f"step{step} len={len(r['ids'])} {classify(r['text'])} :: "
                      f"{r['text'][-120:]!r}")
        print(f"step{step} all n={allsum['n']} diag={allsum['diagnose']:.2f} "
              f"ovr={allsum['override']:.2f} abst={allsum['abstain']:.2f} | "
              f"noncap n={ncsum['n']} len={ncsum['len']:.0f} "
              f"diag={ncsum['diagnose']:.2f} ovr={ncsum['override']:.2f} "
              f"abst={ncsum['abstain']:.2f} {ncsum['counts']}")

    lines = [
        r"\begin{tabular}{rrrrrrr}",
        r"\toprule",
        r" & \multicolumn{2}{c}{All rollouts} & \multicolumn{4}{c}{Non-truncated subset} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-7}",
        r"Step & $n$ & Diagnose/Override & $n$ & Len & Diagnose & Override \\",
        r" & & (\%) & & & (\%) & (\%) \\",
        r"\midrule",
    ]
    for step, a, nc in steps:
        lines.append(
            f"{step} & {a['n']} & "
            f"{100 * a['diagnose']:.0f}/{100 * a['override']:.0f} & "
            f"{nc['n']} & {nc['len']:.0f} & "
            f"{100 * nc['diagnose']:.0f} & {100 * nc['override']:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"phase1_stratified_{args.slug}.tex")
    open(path, "w").write("\n".join(lines) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
