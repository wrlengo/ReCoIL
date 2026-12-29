"""MIG (1g.10gb) feasibility probe for Ouro-2.6B-Thinking.

Answers exactly two numbers:
  - peak GPU memory at batch 1, 256 tokens (then 1024 if it fits)
  - generation throughput in tok/s
Also prints the environment versions so we can confirm the MIG nodes use the
same transformers/peft as env/ouro455.
"""
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import peft
import transformers

M = os.environ["MODEL"]
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True, local_files_only=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

p = ("A payphone charges 20 cents per minute after the first 16 minutes. "
     "How much does a 36-minute call cost?")
text = tok.apply_chat_template([{"role": "user", "content": p}],
                               tokenize=False, add_generation_prompt=True)
enc = tok(text, return_tensors="pt").to("cuda")

props = torch.cuda.get_device_properties(0)
total_gb = props.total_memory / 1e9
print(f"torch {torch.__version__} | transformers {transformers.__version__} "
      f"| peft {peft.__version__}", flush=True)
print(f"device {props.name} | total {total_gb:.2f} GB | sm {props.major}.{props.minor}",
      flush=True)

model = AutoModelForCausalLM.from_pretrained(
    M, torch_dtype=torch.bfloat16, trust_remote_code=True,
    local_files_only=True, device_map={"": 0}).eval()
print(f"after load: allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB, "
      f"peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)


def run(n):
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=n, do_sample=False,
                             pad_token_id=tok.pad_token_id,
                             eos_token_id=tok.eos_token_id,
                             exit_at_step=3, use_cache=True)
    torch.cuda.synchronize()
    dt = time.time() - t0
    nt = out.shape[1] - enc["input_ids"].shape[1]
    print(f"n={n}: {dt:.1f}s, {nt / dt:.2f} tok/s, "
          f"peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
    return nt / dt


run(8)  # warmup
tps256 = run(256)
if torch.cuda.max_memory_allocated() / 1e9 < 0.82 * total_gb:
    run(1024)
else:
    print(f"skip n=1024: peak already "
          f"{torch.cuda.max_memory_allocated() / 1e9:.2f} GB of {total_gb:.2f}", flush=True)
