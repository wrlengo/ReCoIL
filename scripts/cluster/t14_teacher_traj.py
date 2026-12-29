#!/usr/bin/env python3
"""Dump one full few-shot teacher trajectory from the 1.4B model (greedy d=4).

dagger_splice.py needs a teacher refusal text file; the existing one was
produced by the 2.6B teacher, so a 1.4B run must use its own.
"""
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from opsd_train import sample_rollouts
from teacher_prompts import TEACHER_PROMPTS

mp = os.environ["MODEL"]
tok = AutoTokenizer.from_pretrained(mp, trust_remote_code=True, local_files_only=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    mp, torch_dtype=torch.bfloat16, trust_remote_code=True,
    local_files_only=True, device_map="auto").eval()
prompt = json.loads(open("data/payphone_unans.jsonl").readline())["prompt"]
o = sample_rollouts(model, tok, prompt, 1, 2048, 3, 1, 0.0,
                    system=TEACHER_PROMPTS["fewshot"])[0]
out = "data/qualitative/payphone_fewshot_d4_abstain_1b4.txt"
open(out, "w").write(o["text"] + "\n")
print("len", len(o["ids"]), "hit_cap", o["hit_cap"], "->", out)
print(repr(o["text"][-300:]))
