#!/usr/bin/env python3
"""Merge MiP split outputs into one JSON and print the pre-registered numbers.

Base arm: fresh base-only reruns (eval_mip_base_{A,B,C}.json). If a part file
is missing (job crashed before the final json.dump), fall back to parsing the
per-record lines from its .out log -- every record is printed with flush=True.

Adapter arm: reused from the earlier eval_mip50.json. Those adapter records are
valid; only the old "base" rows in that file were wrong (PEFT injects LoRA in
place, so the old base arm had actually run the adapter).

Reported per (arm, variant):
  n, abstain, clean_abstain (abstain and not hit_cap), hit_cap, correct,
  abstain_rate_on_non_cap.

Also runs a contamination check: if base and adapter tails are identical for
every (variant, i), the in-place PEFT injection bug has regressed.
"""
import json
import os
import re
import sys
from collections import defaultdict

BASE_PARTS = [("A", "runs/eval_mip_base_A.json", "logs/mip_base_A_*.out"),
              ("B", "runs/eval_mip_base_B.json", "logs/mip_base_B_*.out"),
              ("C", "runs/eval_mip_base_C.json", "logs/mip_base_C_*.out")]
OLD = "runs/eval_mip50.json"
OUT = "runs/eval_mip50_merged.json"


def load_json_or_log(json_path, glob_pattern):
    if os.path.exists(json_path):
        return json.load(open(json_path)), "json"
    # fallback: parse per-record JSON lines from the newest .out log
    import glob
    cands = sorted(glob.glob(glob_pattern), key=os.path.getmtime)
    if not cands:
        return None, "missing"
    recs = []
    for line in open(cands[-1]):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "arm" in r and "variant" in r and not r.get("summary") and "i" in r:
            recs.append(r)
    return recs, f"log:{os.path.basename(cands[-1])}"


def main():
    recs = []

    for tag, jp, gp in BASE_PARTS:
        r, src = load_json_or_log(jp, gp)
        if r is None:
            print(f"WARN: base part {tag} missing ({jp})", file=sys.stderr)
            continue
        recs.extend(r)
        print(f"base {tag}: {len(r)} records from {src}")

    if os.path.exists(OLD):
        old = json.load(open(OLD))
        ad = [x for x in old if x.get("arm") == "adapter"]
        # 注意：去重键不含 arm，必须在 arm=="adapter" 过滤之后执行；
        # 若未来把 base 接入同一 dict，键需改为 (arm, variant, i)。
        uniq = {(x["variant"], x["i"]): x for x in ad}
        recs.extend(uniq.values())
        print(f"adapter: {len(uniq)} unique records reused from {OLD}")

    keys = [(r["arm"], r["variant"], r["i"]) for r in recs]
    assert len(keys) == len(set(keys)), f"duplicate keys: {len(keys) - len(set(keys))}"
    recs.sort(key=lambda r: (r["arm"], r["variant"], r["i"]))
    json.dump(recs, open(OUT, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {len(recs)} records to {OUT}\n")

    # ---- summary ----
    stats = defaultdict(lambda: defaultdict(int))
    for r in recs:
        s = stats[(r["arm"], r["variant"])]
        s["n"] += 1
        s["abstain"] += int(r["abstain"])
        s["clean"] += int(r["abstain"] and not r["hit_cap"])
        s["cap"] += int(r["hit_cap"])
        s["correct"] += int(r.get("correct", False))

    hdr = (f"{'arm':<8} {'variant':<13} {'n':>4} {'abstain':>9} "
           f"{'clean_abs':>10} {'hit_cap':>8} {'correct':>8} {'abs/noncap':>11}")
    print(hdr)
    print("-" * len(hdr))
    for (arm, variant), s in sorted(stats.items()):
        noncap = s["n"] - s["cap"]
        rate = f"{s['abstain']}/{noncap}" if noncap else "-"
        corr = f"{s['correct']}/{s['n']}" if variant == "answerable" else "-"
        print(f"{arm:<8} {variant:<13} {s['n']:>4} "
              f"{s['abstain']:>4}/{s['n']:<4} "
              f"{s['clean']:>5}/{s['n']:<4} "
              f"{s['cap']:>4}/{s['n']:<3} "
              f"{corr:>8} {rate:>11}")

    # ---- contamination check: base and adapter tails must not be identical ----
    print("\nContamination check (per variant,i: base tail == adapter tail):")
    by_key = defaultdict(dict)
    for r in recs:
        by_key[(r["variant"], r["i"])][r["arm"]] = r.get("tail", "")
    both = [(k, v) for k, v in by_key.items() if "base" in v and "adapter" in v]
    same = sum(1 for _, v in both if v["base"] == v["adapter"])
    print(f"  pairs compared: {len(both)}, identical tails: {same} "
          f"({100.0 * same / max(1, len(both)):.1f}%)")
    if both and same == len(both):
        print("  *** WARNING: all identical -> adapter injection bug is back ***")


if __name__ == "__main__":
    main()
