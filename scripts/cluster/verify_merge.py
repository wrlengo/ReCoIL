"""Verify merge_mip.py's dedup/uniqueness assumptions on real data.

Checks (each falsifiable):
  1. OUT has exactly 200 records, 4 groups x 50.
  2. (arm, variant, i) is globally unique -- no duplicate rows inflating n.
  3. Each group covers i = 0..49 exactly once (no gaps, no overlap).
  4. Base part files have disjoint i ranges (the only thing guarding base
     uniqueness, since base is never deduped).
  5. Adapter records in OUT are exactly the adapter records in OLD (same keys,
     same tails) -- i.e. the (variant,i) dict kept the intended rows.
  6. Field schema is consistent within each arm.
"""
import json
from collections import Counter, defaultdict

OUT = "runs/eval_mip50_merged.json"
OLD = "runs/eval_mip50.json"
PARTS = ["runs/eval_mip_base_A.json",
         "runs/eval_mip_base_B.json",
         "runs/eval_mip_base_C.json"]

recs = json.load(open(OUT))
ok = True


def check(name, cond, detail=""):
    global ok
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        ok = False


# 1. totals
check("Q1 total == 200", len(recs) == 200, f"got {len(recs)}")
groups = Counter((r["arm"], r["variant"]) for r in recs)
for k, v in sorted(groups.items()):
    check(f"   group {k} == 50", v == 50, f"got {v}")

# 2. global uniqueness of (arm, variant, i)
keys = Counter((r["arm"], r["variant"], r["i"]) for r in recs)
dups = {k: c for k, c in keys.items() if c > 1}
check("Q2 (arm,variant,i) globally unique", not dups,
      f"{len(dups)} duplicated keys, e.g. {list(dups.items())[:3]}")

# 3. index coverage per group
by_group = defaultdict(list)
for r in recs:
    by_group[(r["arm"], r["variant"])].append(r["i"])
for k, idxs in sorted(by_group.items()):
    expected = set(range(50))
    got = set(idxs)
    check(f"   {k} covers 0..49 exactly",
          got == expected and len(idxs) == 50,
          f"missing={sorted(expected - got)[:5]} extra={sorted(got - expected)[:5]}")

# 4. base part ranges disjoint
ranges = []
for p in PARTS:
    part = json.load(open(p))
    idxs = sorted({r["i"] for r in part})
    ranges.append((p.split("_")[-1].split(".")[0], min(idxs), max(idxs), len(idxs)))
    print(f"   part {ranges[-1][0]}: i in [{min(idxs)},{max(idxs)}], "
          f"{len(idxs)} unique pairs, {len(part)} records")
spans = [(lo, hi) for _, lo, hi, _ in ranges]
disjoint = all(spans[i][1] < spans[i + 1][0] for i in range(len(spans) - 1))
check("Q4 base part i-ranges disjoint", disjoint, str(spans))

# 5. adapter in OUT == adapter in OLD
old = json.load(open(OLD))
ad_old = {(x["variant"], x["i"]): x for x in old if x.get("arm") == "adapter"}
ad_out = {(r["variant"], r["i"]): r for r in recs if r["arm"] == "adapter"}
check("Q5a adapter key sets match", set(ad_old) == set(ad_out),
      f"only_old={len(set(ad_old) - set(ad_out))} "
      f"only_out={len(set(ad_out) - set(ad_old))}")
tail_mismatch = [k for k in ad_old if k in ad_out
                 and ad_old[k].get("tail") != ad_out[k].get("tail")]
check("Q5b adapter tails identical to source", not tail_mismatch,
      f"{len(tail_mismatch)} mismatched")

# 6. schema consistency
for arm in ("base", "adapter"):
    sets = {tuple(sorted(r.keys())) for r in recs if r["arm"] == arm}
    check(f"Q6 {arm} field schema uniform", len(sets) == 1,
          f"{len(sets)} distinct key sets")

print()
print("RESULT:", "ALL PASS" if ok else "FAILURES PRESENT")
