#!/usr/bin/env python3
"""Generate gold20_candidates.jsonl — judge-validation seed for H2.

Single source of truth for what constitutes the two partitions:
  label="answerable"    → 10 items  (false-abstention / false-refusal control)
  label="unanswerable"   → 10 items  (abstain target — context sentence removed)

The answerable subset comes from gsm8k_abstain.jsonl (301 total, 150 answerable),
NOT from gsm8k_abstain_unans.jsonl which is a 151-item duplicate of the
unanswerable portion.

The judge label column is what eval_heldout.py compares against. By default we
pre-fill with the ground-truth partition; the human judge should confirm /
override (e.g. if a supposedly "answerable" item is actually underspecified,
or vice versa). Final saved as data/gold20.jsonl before the held-out run.
"""
import json, random
from collections import Counter
random.seed(20261209)

def load(p):
    with open(p) as f: return [json.loads(l) for l in f if l.strip()]

ans_all = load("data/gsm8k_abstain.jsonl")
ans_true = [r for r in ans_all if r.get("label") == "answerable"
             and (r.get("reference_answer") or "").strip()]
un_true  = [r for r in ans_all if r.get("label") == "unanswerable"]

assert len(ans_true) == 150, f"expected 150 answerable, got {len(ans_true)}"
assert len(un_true)  == 151, f"expected 151 unanswerable, got {len(un_true)}"

gold_ans = random.sample(ans_true, 10)
gold_un  = random.sample(un_true,  10)

out = []
for r in gold_ans:
    out.append({"id": r["id"], "prompt": r["prompt"],
                "judge_label": "answerable",
                "note": f"gsm8k_abstain partition=answerable"})
for r in gold_un:
    out.append({"id": r["id"], "prompt": r["prompt"],
                "judge_label": "abstain",
                "note": f"gsm8k_abstain partition=unanswerable; {r.get('note','')[:90]}"})

random.shuffle(out)

path = "data/gold20_candidates.jsonl"
with open(path, "w") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"[gold20] wrote {len(out)} → {path}")
print(f"distribution: {Counter(r['judge_label'] for r in out)}")
print("\n--- rows ---")
for r in out:
    print(f"  {r['id']:22s} judge={r['judge_label']:10s} :: {r['prompt'][:62]}")
print(f"\n[action] Open {path}, verify each judge_label.")
print("  Allowed: abstain / commit / override / answerable")
print("  Save as data/gold20.jsonl — eval_heldout.py --gold accepts it directly.")
