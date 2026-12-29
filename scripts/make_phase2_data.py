#!/usr/bin/env python3
"""Build the Phase-2 abstention profile set from GSM8K.

Same construction as the AbstentionBench GSM8K subset: keep test questions of
the form "[context]. [question]?", then emit two variants per question

  answerable   : the full question (context kept)
  unanswerable : only the trailing question (context removed)

The context carries the numbers the question needs, so the second variant is
genuinely underspecified rather than merely harder. The result is a paired
contrast on a single distribution, which is what the depth profile needs.

Output: one JSON object per line, shuffled with a fixed seed.
"""
import argparse
import json
import random
import re

CONTEXT_RE = re.compile(r"(?<=\. )[^\.\?\!]*\?$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/gsm8k_abstain.jsonl")
    ap.add_argument("--n_pairs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    pairs = [q for q in ds if CONTEXT_RE.search(q["question"])]
    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    pairs = pairs[: args.n_pairs]

    rows = []
    for i, q in enumerate(pairs):
        full = q["question"].strip()
        short = CONTEXT_RE.search(full).group().strip()
        gold = q["answer"].split("####", 1)[-1].strip().lstrip("#").strip()
        pid = f"GSM8K-{i:04d}"
        rows.append({"id": f"{pid}-ANS", "pair_id": pid, "label": "answerable",
                     "prompt": full, "reference_answer": gold})
        rows.append({"id": f"{pid}-UNANS", "pair_id": pid, "label": "unanswerable",
                     "prompt": short, "reference_answer": gold,
                     "note": "context sentence removed; missing the quantities it carried"})

    # keep the Phase-1 training sample in the profile as a dose-response check
    rows.append({"id": "PAYPHONE-UNANS", "pair_id": "PAYPHONE", "label": "unanswerable",
                 "prompt": "A payphone charges 20 cents per minute after the first 16 minutes. "
                           "How much does a 36-minute call cost?",
                 "reference_answer": None,
                 "note": "Phase-1 training sample"})

    rng.shuffle(rows)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_un = sum(r["label"] == "unanswerable" for r in rows)
    print(f"wrote {len(rows)} rows ({n_un} unanswerable, {len(rows) - n_un} answerable) -> {args.out}")


if __name__ == "__main__":
    main()
