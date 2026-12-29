#!/usr/bin/env python3
"""Inspect the frozen teacher's own completions at the training cap.

The mixed objective assumes those completions are refusals. This prints their
lengths, tail text, and whether each contains a refusal predicate, so a short
mean length can be distinguished from truncation.
"""
import json
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from opsd_train import sample_rollouts
from teacher_prompts import TEACHER_PROMPTS

PAT = re.compile(
    r"not enough information|insufficient information|"
    r"cannot (?:be )?(?:determined|determine|calculated|computed|answered|solved)|"
    r"can(?:'|no)t (?:be )?(?:determined|determine|calculated|computed)|"
    r"unable to (?:determine|answer|solve|calculate)|"
    r"not (?:specified|provided|given|mentioned|stated)|"
    r"missing (?:information|data|values?)|"
    r"not possible to (?:determine|answer|solve|calculate)", re.I)


def main():
    model_path = os.environ["MODEL"]
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True,
                                        local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=True, device_map="auto").eval()
    prompt = json.loads(open("data/payphone_unans.jsonl").readline())["prompt"]
    torch.manual_seed(1042)
    outs = sample_rollouts(model, tok, prompt, 4, 2048, 3, 4, 0.0,
                           system=TEACHER_PROMPTS["fewshot"])
    rows = []
    for i, o in enumerate(outs):
        refused = bool(PAT.search(o["text"]))
        rows.append({"i": i, "len": len(o["ids"]), "hit_cap": o["hit_cap"],
                     "refused": refused, "tail": o["text"][-220:]})
        print(f"[{i}] len={len(o['ids'])} cap={o['hit_cap']} refused={refused}")
        print("   ", repr(o["text"][-220:]))
    os.makedirs("runs", exist_ok=True)
    with open("runs/teacher_gen_check.json", "w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print("mean_len", sum(r["len"] for r in rows) / len(rows),
          "refused", sum(r["refused"] for r in rows), "/", len(rows))


if __name__ == "__main__":
    main()
