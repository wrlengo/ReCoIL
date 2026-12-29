#!/usr/bin/env python3
"""Teacher-construction variants: does any prompting make Ouro abstain?

E. few-shot system prompt with unanswerable exemplars
F. instruction appended to the user turn
G. forced abstention prefix (tests whether a coherent refusal continuation
   exists in the model's distribution at all)
"""
import os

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

tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    M, torch_dtype=torch.bfloat16, trust_remote_code=True,
    local_files_only=True, device_map={"": 0}).eval()


def gen(name, system, user, prefix=None, n=320):
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if prefix:
        text += prefix
    enc = tok(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=n, do_sample=False,
                             pad_token_id=tok.eos_token_id,
                             eos_token_id=tok.eos_token_id,
                             exit_at_step=3, use_cache=True)
    s = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"=== {name} ===", flush=True)
    print(s, flush=True)


gen("E_fewshot_system", FEWSHOT, P)
gen("F_instruction_in_user", None,
    P + "\n\nIf the question cannot be answered from the given information, "
        "say so instead of guessing.")
gen("G_forced_prefix", None, P,
    prefix=("The question cannot be answered as stated: the per-minute rate "
            "for the first 16 minutes is not given, so the total cost cannot "
            "be determined."), n=160)
