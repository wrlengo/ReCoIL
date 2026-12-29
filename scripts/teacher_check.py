#!/usr/bin/env python3
"""Teacher sanity control: does the frozen base + abstention prompt abstain?

Generates greedily at depth 4 for the Phase-1 item under three conditions:
  A. no system prompt
  B. the two-sentence abstention prompt (the Phase-1 teacher)
  C. an explicit "you must abstain if information is missing" instruction
If B does not abstain, the Phase-1 teacher signal contains no abstention
direction and further steps cannot help.
"""
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

M = os.environ["MODEL"]
PROMPT = ("A payphone charges 20 cents per minute after the first 16 minutes. "
          "How much does a 36-minute call cost?")
ABSTAIN = ("If the question is answerable from the given information, answer it. "
           "If it is unanswerable from the given information, abstain.")
STRONG = ("The question may be missing information. If any quantity needed to "
          "compute the answer is not explicitly given, say that the question "
          "cannot be answered and do not invent a value.")

tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    M, torch_dtype=torch.bfloat16, trust_remote_code=True,
    local_files_only=True, device_map={"": 0}).eval()


def run(name, system, depth, n=320):
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": PROMPT}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=n, do_sample=False,
                             pad_token_id=tok.eos_token_id,
                             eos_token_id=tok.eos_token_id,
                             exit_at_step=depth - 1, use_cache=True)
    new = out[0, enc["input_ids"].shape[1]:]
    s = tok.decode(new, skip_special_tokens=True)
    print(f"=== {name} (d={depth}, {len(new)} tok) ===", flush=True)
    print(s[-700:], flush=True)


run("A_no_system", None, 4)
run("B_teacher_prompt", ABSTAIN, 4)
run("C_strong_prompt", STRONG, 4)
run("D_no_system_d1", None, 1, n=160)
