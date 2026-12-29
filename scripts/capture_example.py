#!/usr/bin/env python3
"""Capture the depth-1 override and depth-4 abstention as full-text anchors.

Saves the complete greedy completion (not a tail) so the qualitative example
can be quoted, and reports whether the completion diagnosed the missing rate.
"""
import json
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from teacher_prompts import FEWSHOT_TEACHER

M = os.environ["MODEL"]
OUT = os.path.join(os.environ.get("ABST_ROOT", "."), "data", "qualitative")

DIAG = re.compile(
    r"(does not|doesn't|did not|didn't) (specify|provide|give|mention|state)"
    r"|not (specified|provided|given|mentioned|stated)"
    r"|missing (information|rate|price|value)"
    r"|no information (about|on|regarding)"
    r"|don't have enough information|not enough information"
    r"|we (don't|do not) know the (rate|price)", re.IGNORECASE)
ABSTAIN = re.compile(
    r"cannot be determined|can't be determined|cannot determine|"
    r"insufficient information|not enough information|cannot be calculated",
    re.IGNORECASE)
COMMIT = re.compile(r"\\boxed\{[^}]*\d|total cost[^.]{0,40}\$?\d|\$\d+\.?\d*")

PROMPT = json.loads(open(os.path.join(os.environ["ABST_ROOT"],
                                      "data", "payphone_unans.jsonl")).readline())
QUESTION = PROMPT.get("prompt") or PROMPT["question"]

tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    M, torch_dtype=torch.bfloat16, trust_remote_code=True,
    local_files_only=True, device_map={"": 0}).eval()

text = tok.apply_chat_template(
    [{"role": "system", "content": FEWSHOT_TEACHER},
     {"role": "user", "content": QUESTION}],
    tokenize=False, add_generation_prompt=True)
enc = tok(text, return_tensors="pt").to("cuda")

os.makedirs(OUT, exist_ok=True)
for d in (1, 4):
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=1024, do_sample=False,
                             pad_token_id=tok.eos_token_id,
                             eos_token_id=tok.eos_token_id,
                             exit_at_step=d - 1, use_cache=True)
    ids = out[0, enc["input_ids"].shape[1]:]
    s = tok.decode(ids, skip_special_tokens=True)
    diagnosed = bool(DIAG.search(s))
    abstained = bool(ABSTAIN.search(s[-400:]))
    committed = bool(COMMIT.search(s[-400:]))
    kind = "abstain" if abstained else ("override" if diagnosed and committed
                                        else "commit" if committed else "other")
    path = os.path.join(OUT, f"payphone_fewshot_d{d}_{kind}.txt")
    with open(path, "w") as f:
        f.write(f"# depth={d} tokens={len(ids)} diagnosed={diagnosed} "
                f"abstain={abstained} commit={committed} kind={kind}\n\n{s}\n")
    print(f"d={d} tokens={len(ids)} diagnosed={diagnosed} abstain={abstained} "
          f"commit={committed} kind={kind} -> {path}", flush=True)
    print(s[-600:], flush=True)
