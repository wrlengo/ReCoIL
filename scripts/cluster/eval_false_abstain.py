#!/usr/bin/env python3
"""False-abstention check on answerable GSM8K items.

The payphone DAgger adapter abstains 15/16 on an unanswerable prompt. This
checks whether it over-abstains on *answerable* items (label == answerable in
gsm8k_abstain.jsonl), which would make the method "over-conservative abort"
rather than "calibrated abstention". Greedy by default.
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


def last_number(text):
    nums = re.findall(r"-?\$?\d[\d,]*\.?\d*", text.replace(",", ""))
    if not nums:
        return None
    try:
        return float(nums[-1].replace("$", ""))
    except ValueError:
        return None


def find_answer_position(text, gold):
    """Return char offset of the last numeric match equal to gold."""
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
    ap.add_argument("--data", default="data/gsm8k_abstain.jsonl")
    ap.add_argument("--label", default="answerable")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--arms", default="base,adapter",
                    help="comma-separated arms to run (base,adapter)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.data)]
    items = [x for x in items if x.get("label") == args.label][: args.n]
    end = args.end if args.end is not None else len(items)
    slice_start = args.start
    items = items[slice_start:end]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                        local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=True, device_map={"": 0})
    # IMPORTANT: PeftModel.from_pretrained injects LoRA in place into `base`.
    # Finish the base arm BEFORE building the adapter.
    arm_order = [a.strip() for a in args.arms.split(",") if a.strip()]
    if "base" in arm_order and "adapter" in arm_order:
        arm_order = ["base", "adapter"]

    out = []
    for arm in arm_order:
        if arm == "base":
            model = base.eval()
        elif arm == "adapter" and args.adapter not in ("", "none"):
            model = PeftModel.from_pretrained(base, args.adapter).eval()
        else:
            continue
        n_abs = n_ans = n_correct = n_cap = 0
        for it in items:
            o = sample_rollouts(model, tok, it["prompt"], 1, args.max_new_tokens,
                                args.depth - 1, 1, args.temperature,
                                think=False, system=None)[0]
            abst = tail_abstain(o["text"])
            pred = last_number(o["text"])
            ref = it.get("reference_answer")
            try:
                correct = (pred is not None and ref is not None
                           and abs(pred - float(ref)) < 1e-6)
            except ValueError:
                correct = False
            ans_pos = None
            if not abst and ref is not None:
                try:
                    ans_pos = find_answer_position(o["text"], float(ref))
                except ValueError:
                    pass
            rec = {"arm": arm, "id": it.get("id"), "abstain": abst,
                   "hit_cap": o["hit_cap"], "pred": pred, "ref": ref,
                   "correct": correct,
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
        print(json.dumps({"summary": True, "arm": arm, "n": len(items),
                          "abstain": n_abs, "answered": n_ans,
                          "correct": n_correct, "hit_cap": n_cap},
                         ensure_ascii=False), flush=True)
    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
