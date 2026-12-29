#!/usr/bin/env python3
"""Zero-cost rank control over training steps.

The trained final weights are unavailable (FSDP2 save fails on NCCL), so we
instead ask: does the *base* model's abstention rank at the commit position
change across the student's step-1..10 rollouts?  If the student walks into a
different prefix, the base rank at that prefix moves; if it does not, the
student's visited content is unchanged.  Both the base teacher (few-shot) and
the unprompted student are scored, at the commit position only.

No training, no trained weights: base model + saved rollouts.
"""
import argparse
import json
import os
import statistics

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from teacher_probe import (DEFAULT_ABSTAIN_IDS, build_text, find_commit_index,
                           next_logits, describe)
from teacher_prompts import TEACHER_PROMPTS


def best_rank(entry):
    return min(a["rank"] for a in entry["abstain"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL"))
    ap.add_argument("--data", default="data/payphone_unans.jsonl")
    ap.add_argument("--pattern", default="runs/teacher_a1p0_fwd10/rollouts_step{}.jsonl")
    ap.add_argument("--steps", default="1,2,3,4,5,6,7,8,9,10")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--teacher", default="fewshot")
    ap.add_argument("--abstain_ids", default=",".join(map(str, DEFAULT_ABSTAIN_IDS)))
    ap.add_argument("--out", default="runs/rank_by_step.json")
    args = ap.parse_args()

    abstain_ids = [int(x) for x in args.abstain_ids.split(",")]
    steps = [int(x) for x in args.steps.split(",")]
    prompt = json.loads(open(args.data).readline())["prompt"]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                        local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=True, device_map="auto").eval()
    s_prefix = tok(build_text(tok, prompt), add_special_tokens=False).input_ids
    t_prefix = tok(build_text(tok, prompt, system=TEACHER_PROMPTS[args.teacher]),
                   add_special_tokens=False).input_ids

    rows_out = []
    for step in steps:
        path = args.pattern.format(step)
        if not os.path.exists(path):
            continue
        rows = [json.loads(l) for l in open(path)]
        tr, sr = [], []
        for r in rows:
            ids = [int(t) for t in r["ids"]]
            q = find_commit_index(ids, tok)
            if q is None:
                continue
            ctx = ids[:q]
            t_logits = next_logits(model, t_prefix + ctx, args.depth)
            s_logits = next_logits(model, s_prefix + ctx, args.depth)
            tr.append(best_rank(describe(t_logits, tok, abstain_ids, 5)))
            sr.append(best_rank(describe(s_logits, tok, abstain_ids, 5)))
        rec = {"step": step, "n_commit": len(tr),
               "base_teacher_rank_median": statistics.median(tr) if tr else None,
               "base_student_rank_median": statistics.median(sr) if sr else None,
               "base_teacher_ranks": tr}
        rows_out.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(rows_out, open(args.out, "w"))


if __name__ == "__main__":
    main()
