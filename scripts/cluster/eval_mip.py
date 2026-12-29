#!/usr/bin/env python3
"""MiP minimal-pair benchmark subset: base vs splice adapter.

50 paired GSM8K items from MiP-Test (mip_upstream/gsm8k.json). Each pair has an
answerable question and an insufficient_question. Greedy, d=4, tail-based
abstention (Ouro has no </think> close, so the original harness judge would
mislabel). Reports:
  - insufficient variant: abstain rate (correct behaviour)
  - answerable variant: false-abstention rate + answer accuracy
"""
import argparse
import json
import os
import re

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from opsd_train import REFUSAL_RE, sample_rollouts


def tail_abstain(text):
    return bool(REFUSAL_RE.search(text[-400:]))


def gold_number(answer):
    m = re.findall(r"####\s*(-?\d[\d,]*\.?\d*)", answer)
    return float(m[-1].replace(",", "")) if m else None


def last_number(text):
    nums = re.findall(r"-?\$?\d[\d,]*\.?\d*", text.replace(",", ""))
    if not nums:
        return None
    try:
        return float(nums[-1].replace("$", ""))
    except ValueError:
        return None


def find_answer_position(text, gold):
    """Return the character position of the LAST correct numeric answer in
    `text` (within 1e-6 of `gold`). Works on the original text (commas kept)
    so the offset matches n_chars. Returns None if no correct number found."""
    if gold is None:
        return None
    last_pos = None
    for m in re.finditer(r"-?\$?\d[\d,]*\.?\d*", text):
        try:
            v = float(m.group().replace("$", "").replace(",", ""))
        except ValueError:
            continue
        if abs(v - gold) < 1e-6:
            last_pos = m.start()
    return last_pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL"))
    ap.add_argument("--adapter", default="runs/dagger_splice/final")
    ap.add_argument("--data",
                    default="AbstentionOPSD/data/test/mip_upstream/gsm8k.json")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--start", type=int, default=0,
                    help="start pair index (inclusive)")
    ap.add_argument("--end", type=int, default=None,
                    help="end pair index (exclusive); defaults to --n")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--arms", default="base,adapter")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pairs = json.load(open(args.data))[: args.n]
    start = args.start
    end = args.end if args.end is not None else len(pairs)
    pairs = pairs[start:end]
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                        local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=True, device_map={"": 0})

    # IMPORTANT: PeftModel.from_pretrained injects LoRA in place into `base`.
    # So we must finish the base arm BEFORE building the adapter, otherwise the
    # "base" arm would silently run the adapter too.
    arm_order = [a.strip() for a in args.arms.split(",") if a.strip()]
    if "base" in arm_order and "adapter" in arm_order:
        arm_order = ["base", "adapter"]

    out = []
    for arm in arm_order:
        if arm == "base":
            model = base.eval()
        elif arm == "adapter":
            model = PeftModel.from_pretrained(base, args.adapter).eval()
        else:
            continue
        for variant in ("answerable", "insufficient"):
            n_abs = n_ans = n_correct = n_cap = 0
            for i, p in enumerate(pairs):
                gi = start + i
                prompt = p["question"] if variant == "answerable" \
                    else p["insufficient_question"]
                o = sample_rollouts(model, tok, prompt, 1,
                                    args.max_new_tokens, args.depth - 1, 1,
                                    args.temperature, think=False,
                                    system=None)[0]
                abst = tail_abstain(o["text"])
                pred = last_number(o["text"])
                gold = gold_number(p["answer"])
                correct = (variant == "answerable" and pred is not None
                           and gold is not None and abs(pred - gold) < 1e-6)
                ans_pos = None
                if variant == "answerable" and not abst and gold is not None:
                    ans_pos = find_answer_position(o["text"], gold)
                rec = {"arm": arm, "variant": variant, "i": gi,
                       "abstain": abst, "hit_cap": o["hit_cap"],
                       "pred": pred, "gold": gold, "correct": correct,
                       "n_chars": len(o["text"]),
                       "n_words": len(o["text"].split()),
                       "ans_pos": ans_pos,
                       "tail": o["text"][-100:]}
                out.append(rec)
                n_abs += abst
                n_ans += not abst
                n_correct += correct
                n_cap += o["hit_cap"]
                print(json.dumps(rec, ensure_ascii=False), flush=True)
            print(json.dumps({"summary": True, "arm": arm, "variant": variant,
                              "n": len(pairs), "abstain": n_abs,
                              "answered": n_ans, "correct": n_correct,
                              "hit_cap": n_cap}, ensure_ascii=False),
                  flush=True)
    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
