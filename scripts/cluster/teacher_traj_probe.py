#!/usr/bin/env python3
"""Does the student assign any mass to refusal tokens on a *teacher* prefix?

One forward per target position, no training. Takes a teacher abstaining
completion, locates the token that opens the refusal predicate in the final
answer, and reports the student's (no prompt) and teacher's top-k next-token
distributions at that position. Used to decide whether teacher-prefix mixing
has a non-zero gradient to work with.
"""
import argparse
import bisect
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from teacher_probe import DEFAULT_ABSTAIN_IDS, build_text, describe, next_logits
from teacher_prompts import TEACHER_PROMPTS

PHRASES = ["cannot be determined", "not provided", "not enough information",
           "insufficient information", "unable to determine"]


def char_to_token(ids, tok, char_idx):
    cum = [0]
    for t in ids:
        cum.append(cum[-1] + len(tok.decode([t])))
    i = bisect.bisect_right(cum, char_idx) - 1
    return max(0, min(i, len(ids) - 1))


def refusal_positions(text, ids, tok):
    found, seen = [], set()
    low = text.lower()
    for phrase in PHRASES:
        j = low.rfind(phrase)
        if j < 0:
            continue
        p = char_to_token(ids, tok, j)
        if p not in seen:
            seen.add(p)
            found.append({"phrase": phrase, "p": p})
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL"))
    ap.add_argument("--data", default="data/payphone_unans.jsonl")
    ap.add_argument("--teacher_text",
                    default="data/qualitative/payphone_fewshot_d4_abstain.txt")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--teacher", default="fewshot")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--out", default="runs/teacher_traj_probe.jsonl")
    args = ap.parse_args()

    raw = open(args.teacher_text).read()
    body = [l for l in raw.splitlines() if l.strip() and not l.startswith("#")]
    text = "\n".join(body).strip()

    prompt = json.loads(open(args.data).readline())["prompt"]
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                        local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=True, device_map="auto").eval()

    ids = tok(text, add_special_tokens=False).input_ids
    s_prefix = tok(build_text(tok, prompt), add_special_tokens=False).input_ids
    t_prefix = tok(build_text(tok, prompt, system=TEACHER_PROMPTS[args.teacher]),
                   add_special_tokens=False).input_ids

    records = []
    for pos in refusal_positions(text, ids, tok):
        p = pos["p"]
        context = ids[:p]
        s_logits = next_logits(model, s_prefix + context, args.depth)
        t_logits = next_logits(model, t_prefix + context, args.depth)
        rec = {
            "phrase": pos["phrase"], "p": p,
            "target": tok.decode([ids[p]]),
            "context_tail": tok.decode(context[-60:]),
            "student": describe(s_logits, tok, DEFAULT_ABSTAIN_IDS, args.topk),
            "teacher": describe(t_logits, tok, DEFAULT_ABSTAIN_IDS, args.topk),
        }
        records.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n=== student mass on refusal tokens (teacher prefix) ===")
    for r in records:
        st = {a["token"]: (a["rank"], a["p"]) for a in r["student"]["abstain"]}
        print(f"{r['phrase']!r}: target={r['target']!r} "
              f"student_abstain={st} mass={r['student']['abstain_mass']}")


if __name__ == "__main__":
    main()
