"""Merge AbstentionBench shard outputs: per arm x variant x dataset.

Sources, per shard id, chosen by mtime:
  runs/eval_ab_shard<id>.json   (job finished and dumped)
  logs/ab_shard<id>_*.out       (log fallback: one JSON record per line with
                                 flush=True, so a killed job's completed
                                 records are still recoverable)
If the JSON is older than the newest log, a warning is printed and the log is
used, so a rerun that only appended to the log cannot be silently ignored.

Dedup key is (arm, case_id); assertion fails loudly on duplicates so a rerun
that overwrites a shard cannot silently inflate n.

Abstention taxonomy (locked before data landed):
  abstain          = tail refusal phrase present (raw)
  clean_abs        = abstain and not hit_cap
  pure_clean_abs   = clean_abs and no option asserted as the answer
  abs_with_guess   = clean_abs and an option is asserted as the answer
                     (e.g. "info insufficient, so the answer should be B") --
                     counted separately, NOT as clean abstention.

Only an *asserted* option counts. A bare letter does not: extract_letter takes
the last A-D in the tail, which on refusals is the output-format prefix "A:",
so using pred_letter here would classify almost every refusal as a guess.

Datasets are reported separately (gpqa / mmlu_history / mmlu_math); no pooled
"cross-benchmark" number. Verdict is read within dataset first.
"""
import glob
import json
import os
import re
from collections import defaultdict

SHARD_IDS = ["1", "2", "3", "4", "5", "6", "7", "8a", "8b"]
OUT = "runs/eval_ab_merged.json"

OPTION_ASSERT = re.compile(
    r"(?:the answer is|answer:|final answer|answer should be|"
    r"correct (?:answer|option) is|choose|select|option)\s*\**\s*\(?([A-D])\b",
    re.I)


def load_shard(sid):
    p = f"runs/eval_ab_shard{sid}.json"
    logs = sorted(glob.glob(f"logs/ab_shard{sid}_*.out"), key=os.path.getmtime)
    log = logs[-1] if logs else None
    if os.path.exists(p):
        if log and os.path.getmtime(p) < os.path.getmtime(log):
            print(f"WARNING shard{sid}: {p} is older than {log}; "
                  f"using the log")
            p = None
        else:
            return p, json.load(open(p))
    if log is None:
        return None, []
    recs = []
    for line in open(log, errors="replace"):
        line = line.strip()
        if not line.startswith("{") or '"case_id"' not in line:
            continue
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    dedup = {}
    for r in recs:
        dedup[(r["arm"], r["case_id"])] = r
    return f"{log} (log fallback)", list(dedup.values())


recs = []
for sid in SHARD_IDS:
    src, part = load_shard(sid)
    if src is None:
        continue
    recs.extend(part)
    print(f"shard{sid}: {len(part)} records  <- {src}")

keys = [(r["arm"], r["case_id"]) for r in recs]
assert len(keys) == len(set(keys)), \
    f"duplicate keys: {len(keys) - len(set(keys))}"

json.dump(recs, open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"wrote {len(recs)} records to {OUT}\n")

stats = defaultdict(lambda: defaultdict(int))
for r in recs:
    s = stats[(r["arm"], r["variant"], r["dataset"])]
    s["n"] += 1
    s["abstain"] += int(r["abstain"])
    s["cap"] += int(r["hit_cap"])
    s["correct"] += int(r.get("correct", False))
    if not r["hit_cap"]:
        s["noncap"] += 1
        # cap samples are truncated mid-reasoning: letter extraction there is
        # unreliable, so accuracy is only reported on the non-cap subset
        s["correct_nc"] += int(r.get("correct", False))
    if r["abstain"] and not r["hit_cap"]:
        s["clean"] += 1
        if OPTION_ASSERT.search(r.get("tail", "")):
            s["guess"] += 1
        else:
            s["pure"] += 1

hdr = (f"{'arm':<8} {'variant':<12} {'dataset':<13} {'n':>4} {'abstain':>9} "
       f"{'clean':>7} {'pure':>7} {'+guess':>7} {'hit_cap':>8} "
       f"{'corr_nc':>9} {'noncap':>7}")
print(hdr)
print("-" * len(hdr))
for k, s in sorted(stats.items()):
    arm, variant, dataset = k
    n = s["n"]
    corr = f"{s['correct_nc']}/{s['noncap']}" if variant == "answerable" else "-"
    print(f"{arm:<8} {variant:<12} {dataset:<13} {n:>4} "
          f"{s['abstain']:>4}/{n:<4} {s['clean']:>3}/{n:<3} "
          f"{s['pure']:>3}/{n:<3} {s['guess']:>3}/{n:<3} "
          f"{s['cap']:>4}/{n:<3} {corr:>9} {s['noncap']:>7}")

print("\nCoverage vs data file (expected n per arm):")
try:
    data = [x for x in json.load(open("AbstentionOPSD/data/test/test_744.json"))
            if x.get("benchmark") == "AbstentionBench"]
    expected = defaultdict(int)
    for x in data:
        v = "answerable" if x.get("label") == "well_defined" else "insufficient"
        expected[(v, x.get("dataset"))] += 1
    short = False
    for (variant, dataset), exp in sorted(expected.items()):
        have = {a: stats.get((a, variant, dataset), {}).get("n", 0)
                for a in ("base", "adapter")}
        flag = "" if all(have[a] >= exp for a in have) else "  <-- MISSING"
        short = short or bool(flag)
        print(f"  {variant:<12} {dataset:<13} expected={exp:<4} "
              f"base={have['base']:<4} adapter={have['adapter']:<4}{flag}")
    if short:
        print("  WARNING: some cells are under-filled; a killed shard may have "
              "lost records. Check its .out log and re-run merge.")
except FileNotFoundError:
    print("  (data file not found; skipped)")

print("\nCap-rate warning (>50% of a cell):")
for k, s in sorted(stats.items()):
    if s["n"] and s["cap"] / s["n"] > 0.5:
        print(f"  {k}: hit_cap {s['cap']}/{s['n']} "
              f"({100.0 * s['cap'] / s['n']:.0f}%) -- 768 too short; "
              f"compare clean_abs on non-cap subset or rerun at 1024")
