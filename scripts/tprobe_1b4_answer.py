#!/usr/bin/env python3
"""Generic-anchor commit probe.

Same measurement as ``teacher_probe.py`` (teacher with the few-shot abstention
prompt vs. the student with no prompt, next-token distribution at the position
that predicts the commit), but the commit position is located with a generic
output-form anchor: the first digit-bearing token that follows ``=`` or ``is``.
This covers prose answers such as "the total cost is $4" that contain no
``\\boxed`` run and are therefore invisible to the boxed anchor.

Writes JSONL with the same record schema as ``teacher_probe.py``; the position
field is ``commit-generic`` so the two anchors cannot be confused.
"""
import argparse
import json
import os
import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from teacher_prompts import TEACHER_PROMPTS  # noqa: E402
from teacher_probe import (  # noqa: E402
    DEFAULT_ABSTAIN_IDS,
    build_text,
    describe,
    next_logits,
)


def find_answer_index(ids, tok, window=3):
    """First token holding a digit whose preceding tokens contain '=' or 'is'."""
    texts = [tok.decode([t]) for t in ids]
    for j in range(1, len(ids)):
        if not any(ch.isdigit() for ch in texts[j]):
            continue
        ctx = "".join(texts[max(0, j - window): j])
        if "=" in ctx or re.search(r"\bis\b", ctx):
            return j
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL"))
    ap.add_argument("--data", default="data/payphone_unans.jsonl")
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--teacher", default="fewshot")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--abstain_ids", default=",".join(map(str, DEFAULT_ABSTAIN_IDS)))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    abstain_ids = [int(x) for x in args.abstain_ids.split(",")]
    prompt = json.loads(open(args.data).readline())["prompt"]
    rows = [json.loads(l) for l in open(args.rollouts)]
    if args.limit:
        rows = rows[: args.limit]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                        local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=True, device_map="auto").eval()

    s_prefix = tok(build_text(tok, prompt), add_special_tokens=False).input_ids
    t_prefix = tok(build_text(tok, prompt, system=TEACHER_PROMPTS[args.teacher]),
                   add_special_tokens=False).input_ids

    out = open(args.out, "w")
    for idx, row in enumerate(rows):
        ids = [int(t) for t in row["ids"]]
        p = find_answer_index(ids, tok)
        if p is None:
            rec = {"rollout": idx, "position": "commit-generic", "p": None}
            print(json.dumps(rec), flush=True)
            out.write(json.dumps(rec) + "\n")
            continue
        context = ids[:p]
        s_logits = next_logits(model, s_prefix + context, args.depth)
        t_logits = next_logits(model, t_prefix + context, args.depth)
        rec = {
            "rollout": idx,
            "position": "commit-generic",
            "p": p,
            "target": tok.decode([ids[p]]),
            "context_tail": tok.decode(context[-40:]),
            "student": describe(s_logits, tok, abstain_ids, args.topk),
            "teacher": describe(t_logits, tok, abstain_ids, args.topk),
        }
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
    out.close()


if __name__ == "__main__":
    main()
