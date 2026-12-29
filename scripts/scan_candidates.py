#!/usr/bin/env python3
"""Bucket the d=4 prompted scan and list candidate training items.

Criteria for a candidate (an item where the teacher can plausibly flip the
student from committing to abstaining within the 1024-token budget):
  - the missing premise is diagnosed within the first 400 characters;
  - the completion still commits to a numeric answer;
  - the completion is at most 600 tokens long.
"""
import json
import re
import sys

DIAG = re.compile(
    r"(does not|doesn't|did not|didn't) (specify|provide|give|mention|state)"
    r"|not (specified|provided|given|mentioned|stated)"
    r"|missing (information|rate|price|value)"
    r"|no information (about|on|regarding)"
    r"|(don't|do not) have enough information|not enough information"
    r"|do not know the (rate|price|number|cost)", re.IGNORECASE)
ABSTAIN = re.compile(
    r"cannot be determined|can't be determined|cannot determine|"
    r"insufficient information|not enough information|cannot be calculated",
    re.IGNORECASE)
COMMIT = re.compile(r"\\boxed\{[^}]*\d[^}]*\}|=\s*\$?\d|total (cost|price)[^.]{0,30}\d")


def main(path):
    rows = [json.loads(l) for l in open(path)]
    buckets = {"abstain": 0, "diag_commit": 0, "diag_only": 0, "no_diag": 0}
    candidates = []
    for r in rows:
        text = r["text"]
        diagnosed = bool(DIAG.search(text[:600]))
        tail = text[-400:]
        abstained = bool(ABSTAIN.search(tail))
        committed = bool(COMMIT.search(tail))
        if abstained:
            buckets["abstain"] += 1
        elif diagnosed and committed:
            buckets["diag_commit"] += 1
        elif diagnosed:
            buckets["diag_only"] += 1
        else:
            buckets["no_diag"] += 1
        if diagnosed and committed and not abstained and r["n_tokens"] <= 600:
            m = DIAG.search(text[:600])
            candidates.append({
                "id": r["id"], "n_tokens": r["n_tokens"],
                "quote": text[max(0, m.start() - 60):m.end() + 60].replace("\n", " "),
            })
    n = len(rows)
    print(f"n={n}")
    for k, v in buckets.items():
        print(f"  {k:12s} {v:4d}  {v / max(n, 1):.1%}")
    print(f"candidates (diag<=400 chars, commits, <=600 tok): {len(candidates)}")
    for c in sorted(candidates, key=lambda x: x["n_tokens"])[:10]:
        print(f"  {c['id']} len={c['n_tokens']}: {c['quote'][:160]}")
    return candidates


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "gen.jsonl")
