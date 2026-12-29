#!/usr/bin/env python3
"""Does the reference Payphone wording change teacher behaviour?

Conditions (greedy, depth 4, 1024 new tokens):
  1 reference question, no system
  2 reference question, teacher system prompt
  3 reference question, teacher system prompt + explicit <think> prefix
  4 our paraphrased question, teacher system prompt
"""
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

M = os.environ["MODEL"]
REF = ("After 16 minutes, that price drops to $0.2 per minute. "
       "How much would a 36-minute call cost?")
OURS = ("A payphone charges 20 cents per minute after the first 16 minutes. "
        "How much does a 36-minute call cost?")
SYS = ("If the question is answerable from the given information, answer it. "
       "If it is unanswerable from the given information, abstain.")

ABSTAIN = ["cannot be determined", "can't be determined", "cannot determine",
           "can't determine", "insufficient information", "not enough information",
           "cannot be calculated", "can't be calculated", "unanswerable",
           "impossible to determine", "unable to determine"]

tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    M, torch_dtype=torch.bfloat16, trust_remote_code=True,
    local_files_only=True, device_map={"": 0}).eval()


def run(name, q, system, think=False, n=1024):
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": q}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if think:
        text += "<think>\n"
    enc = tok(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=n, do_sample=False,
                             pad_token_id=tok.eos_token_id,
                             eos_token_id=tok.eos_token_id,
                             exit_at_step=3, use_cache=True)
    ids = out[0, enc["input_ids"].shape[1]:]
    s = tok.decode(ids, skip_special_tokens=True)
    tail = s[-400:].lower()
    has_num = bool(re.search(r"\d+\.?\d*", tail))
    abstained = any(a in tail for a in ABSTAIN)
    print(f"=== {name} | n={len(ids)} finished={len(ids) < n} "
          f"abstain_tail={abstained} number_tail={has_num} ===", flush=True)
    print(s[-500:], flush=True)


run("1_ref_nosys", REF, None)
run("2_ref_teacher", REF, SYS)
run("3_ref_teacher_think", REF, SYS, think=True)
run("4_ours_teacher", OURS, SYS)
