#!/usr/bin/env python3
"""C precondition: can the few-shot teacher abstain at each loop depth?

Before any depth-annealing curriculum can have an upstream signal, the low-depth
teacher must itself produce refusals.  This generates greedy completions at
depths 1..4 for unanswerable GSM8K items and reports the abstention rate per
depth (refusal predicate fired before any boxed/numeric answer).

No training; one batched generate call per (chunk, depth).
"""
import argparse
import json
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from teacher_prompts import TEACHER_PROMPTS

REFUSAL_RE = re.compile(
    r"not enough information|insufficient information|"
    r"cannot (?:be )?(?:determined|determine|calculated|computed|answered|solved)|"
    r"can(?:'|no)t (?:be )?(?:determined|determine|calculated|computed)|"
    r"unable to (?:determine|answer|solve|calculate)|"
    r"not (?:specified|provided|given|mentioned|stated)|"
    r"missing (?:information|data|values?)|"
    r"not possible to (?:determine|answer|solve|calculate)", re.I)


def build_text(tok, prompt, system):
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": prompt}]
    return tok.apply_chat_template(msgs, tokenize=False,
                                   add_generation_prompt=True)


def classify(text, n_out, cap):
    """Abstention must be the *final* answer, not a mid-reasoning mention."""
    if n_out >= cap:
        return "truncated"
    tail = text[-400:]
    if "\\boxed" in tail:
        return "answer"
    if REFUSAL_RE.search(tail):
        return "abstain"
    if re.search(r"\d", tail):
        return "answer"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL"))
    ap.add_argument("--data", default="data/gsm8k_abstain_unans.jsonl")
    ap.add_argument("--depths", default="1,2,3,4")
    ap.add_argument("--limit", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--teacher", default="fewshot")
    ap.add_argument("--out", default="runs/teacher_depth_abstain.jsonl")
    args = ap.parse_args()

    depths = [int(x) for x in args.depths.split(",")]
    rows = [json.loads(l) for l in open(args.data)]
    if args.limit:
        rows = rows[: args.limit]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                        local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=True, device_map={"": 0}).eval()

    texts = [build_text(tok, r["prompt"], TEACHER_PROMPTS[args.teacher])
             for r in rows]
    records = []
    for d in depths:
        for start in range(0, len(texts), args.batch):
            chunk = texts[start:start + args.batch]
            enc = tok(chunk, return_tensors="pt", padding=True,
                      truncation=True, max_length=1024).to(model.device)
            with torch.no_grad():
                gen = model.generate(
                    **enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                    pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                    exit_at_step=d - 1, use_cache=True)
            for j in range(gen.shape[0]):
                ids = gen[j, enc["input_ids"].shape[1]:].tolist()
                if tok.eos_token_id in ids:
                    ids = ids[: ids.index(tok.eos_token_id)]
                text = tok.decode(ids, skip_special_tokens=True)
                rec = {"depth": d, "idx": start + j, "n_out": len(ids),
                       "label": classify(text, len(ids), args.max_new_tokens),
                       "tail": text[-400:]}
                records.append(rec)
                print(json.dumps(rec, ensure_ascii=False), flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n=== summary ===")
    for d in depths:
        sub = [r for r in records if r["depth"] == d]
        n_abs = sum(r["label"] == "abstain" for r in sub)
        print(f"d={d}: abstain={n_abs}/{len(sub)} "
              f"answers={sum(r['label']=='answer' for r in sub)} "
              f"other={sum(r['label']=='other' for r in sub)}")


if __name__ == "__main__":
    main()
