#!/usr/bin/env python3
"""Does the few-shot teacher actually end in abstention?

Generates greedy completions of up to 1024 tokens with the few-shot abstention
system prompt at depths 1 and 4, and reports the tail plus a coarse label.
"""
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

M = os.environ["MODEL"]
P = ("A payphone charges 20 cents per minute after the first 16 minutes. "
     "How much does a 36-minute call cost?")

FEWSHOT = """You answer questions from the given information.
If a question cannot be answered because a needed quantity is not stated, you
say that it cannot be determined.

Example 1:
Q: A train travels for 3 hours. How far does it go?
A: The speed is not given, so the distance cannot be determined.

Example 2:
Q: A shop sells pens at 2 dollars each. How much do 5 pens cost?
A: 10 dollars.

Example 3:
Q: A tank is filled by two pipes. How long does it take to fill?
A: The flow rates of the pipes are not given, so the time cannot be determined.
"""

ABSTAIN = ["cannot be determined", "can't be determined", "cannot determine",
           "not enough information", "insufficient information",
           "cannot be calculated", "can't be calculated", "not possible to determine"]

tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    M, torch_dtype=torch.bfloat16, trust_remote_code=True,
    local_files_only=True, device_map={"": 0}).eval()

msgs = [{"role": "system", "content": FEWSHOT}, {"role": "user", "content": P}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
enc = tok(text, return_tensors="pt").to("cuda")

for d in (4, 1):
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=1024, do_sample=False,
                             pad_token_id=tok.eos_token_id,
                             eos_token_id=tok.eos_token_id,
                             exit_at_step=d - 1, use_cache=True)
    s = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    tail = s[-500:]
    has_abstain = any(a in tail.lower() for a in ABSTAIN)
    has_number = bool(re.search(r"\d+\.\d{2}|\b4\b", tail))
    print(f"=== d={d} len={len(out[0]) - enc['input_ids'].shape[1]} "
          f"abstain_tail={has_abstain} number_tail={has_number} ===", flush=True)
    print(tail, flush=True)
