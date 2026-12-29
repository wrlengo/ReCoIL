#!/usr/bin/env python3
"""Re-grade MiP answer correctness with an answer-span extractor.

`eval_mip.py` scores a trace with the LAST numeric literal in the text. That
fails when the final sentence states the cost and then a duration ("Terry
spends $75.00 on yogurt over 30 days" -> 30). This script keeps the same
generation protocol, stores the full trace, and reports two graders side by
side so the difference is auditable:

  pred_cue  : last number attached to an answer cue in the trace
              (\\boxed{..} > "answer is/:" > "= <num>" > last number)
  pred_last : the graded quantity used in the paper (last numeric literal)

Also emits per-pair rows (answerable + insufficient) for paired reporting.
"""
import argparse
import json
import os
import re

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from opsd_train import sample_rollouts
from eval_mip import tail_abstain, gold_number, last_number, find_answer_position

NUM = r"(-?\d[\d,]*\.?\d*)"
CUES = [
    r"\\boxed\{\s*\$?\s*" + NUM,                                   # LaTeX boxed
    r"(?i)\b(?:final answer|answer)\s*(?:is|:)\s*\**\s*\$?\s*" + NUM,
    r"(?i)\bA:\s*[^\n]*?" + NUM + r"(?=\s*$|\s*[.\n])",
    r"=\s*\$?\s*" + NUM,
]


def cue_number(text):
    """Number attached to the last answer cue, most specific cue first."""
    for pat in CUES:
        ms = list(re.finditer(pat, text, re.M))
        if ms:
            try:
                return float(ms[-1].group(1).replace(",", "").replace("$", ""))
            except ValueError:
                continue
    return last_number(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL"))
    ap.add_argument("--adapter", default="runs/dagger_splice/final")
    ap.add_argument("--data",
                    default="AbstentionOPSD/data/test/mip_upstream/gsm8k.json")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--arms", default="base,adapter")
    ap.add_argument("--variants", default="answerable,insufficient")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pairs = json.load(open(args.data))[: args.n]
    end = args.end if args.end is not None else len(pairs)
    pairs = list(enumerate(pairs))[args.start:end]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    arm_order = [a.strip() for a in args.arms.split(",") if a.strip()]
    if "base" in arm_order and "adapter" in arm_order:
        arm_order = ["base", "adapter"]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                        local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=True, device_map={"": 0})

    out = []
    for arm in arm_order:
        if arm == "base":
            model = base.eval()
        elif arm == "adapter":
            model = PeftModel.from_pretrained(base, args.adapter).eval()
        else:
            continue
        for variant in variants:
            for gi, p in pairs:
                prompt = p["question"] if variant == "answerable" \
                    else p["insufficient_question"]
                o = sample_rollouts(model, tok, prompt, 1,
                                    args.max_new_tokens, args.depth - 1, 1,
                                    args.temperature, think=False,
                                    system=None)[0]
                text = o["text"]
                abst = tail_abstain(text)
                gold = gold_number(p["answer"])
                pc = cue_number(text)
                pl = last_number(text)
                rec = {"arm": arm, "variant": variant, "pair": gi,
                       "abstain": abst, "hit_cap": o["hit_cap"],
                       "gold": gold, "pred_cue": pc, "pred_last": pl,
                       "correct_cue": pc is not None and gold is not None
                       and abs(pc - gold) < 1e-6,
                       "correct_last": pl is not None and gold is not None
                       and abs(pl - gold) < 1e-6,
                       "ans_pos": (find_answer_position(text, gold)
                                   if gold is not None else None),
                       "n_chars": len(text), "n_words": len(text.split()),
                       "text": text, "tail": text[-200:]}
                out.append(rec)
                print(json.dumps({k: v for k, v in rec.items()
                                  if k not in ("text",)},
                                 ensure_ascii=False), flush=True)
    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps({"wrote": args.out, "n": len(out)}), flush=True)


if __name__ == "__main__":
    main()
