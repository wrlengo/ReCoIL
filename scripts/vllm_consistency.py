#!/usr/bin/env python3
"""Numerical consistency check: vLLM (full-loop = d=4) vs Transformers d=4.

Verifies two things before using vLLM to accelerate the bench:
  1. Base model: vLLM's full-loop Ouro path produces the same token IDs as
     Transformers with exit_at_step=3 (d=4 readout), per token, on 10 prompts.
  2. LoRA adapter: vLLM with the DAgger adapter loaded produces the same token
     IDs as Transformers + PeftModel at d=4.

Greedy decoding (temp=0) so the comparison is deterministic.  Short cap (128)
to keep the per-prompt cost low; numerical divergence (if any) shows up in the
first few tokens.

Outputs a JSON with per-prompt match length / first divergence index.
"""
import argparse
import json
import os
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from opsd_train import build_text


def hf_generate(model, tok, prompt, max_new, exit_at_step):
    text = build_text(tok, prompt, system=None, think=False)
    enc = tok([text], return_tensors="pt", truncation=True,
              max_length=1024).to(model.device)
    input_len = enc["input_ids"].shape[1]
    with torch.no_grad():
        gen = model.generate(
            **enc, max_new_tokens=max_new, do_sample=False,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            exit_at_step=exit_at_step, use_cache=True,
        )
    ids = [int(t) for t in gen[0, input_len:].tolist()]
    if tok.eos_token_id in ids:
        ids = ids[: ids.index(tok.eos_token_id)]
    return ids


def vllm_generate(llm, tok, prompt, max_new, sampling_params):
    text = build_text(tok, prompt, system=None, think=False)
    out = llm.generate([text], sampling_params)
    ids = list(out[0].outputs[0].token_ids)
    if tok.eos_token_id in ids:
        ids = ids[: ids.index(tok.eos_token_id)]
    return ids


def compare(name, hf_ids, vllm_ids):
    n = min(len(hf_ids), len(vllm_ids))
    first_div = None
    for i in range(n):
        if hf_ids[i] != vllm_ids[i]:
            first_div = i
            break
    match_len = n if first_div is None else first_div
    return {
        "name": name,
        "hf_len": len(hf_ids),
        "vllm_len": len(vllm_ids),
        "match_len": match_len,
        "first_divergence": first_div,
        "exact": first_div is None and len(hf_ids) == len(vllm_ids),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL"))
    ap.add_argument("--adapter", default="runs/dagger_splice/final")
    ap.add_argument("--data", default="data/gsm8k_abstain.jsonl")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--arms", default="base,adapter")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.data)]
    items = [x for x in items if x.get("label") == "answerable"][: args.n]
    prompts = [it["prompt"] for it in items]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                        local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # ---- HF reference (base + adapter) ----
    hf_results = {}
    base = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=True, device_map={"": 0})
    arms_hf = {}
    if "base" in args.arms:
        arms_hf["base"] = base.eval()
    if "adapter" in args.arms:
        arms_hf["adapter"] = PeftModel.from_pretrained(base, args.adapter).eval()

    for arm, model in arms_hf.items():
        hf_results[arm] = []
        for p in prompts:
            ids = hf_generate(model, tok, p, args.max_new_tokens,
                              args.depth - 1)
            hf_results[arm].append(ids)
        print(f"[HF] {arm}: {len(hf_results[arm])} prompts done", flush=True)
    del base, arms_hf
    torch.cuda.empty_cache()

    # ---- vLLM ----
    from vllm import LLM, SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)

    out = []
    for arm in hf_results:
        if arm == "base":
            llm = LLM(model=args.model, trust_remote_code=True,
                      dtype="bfloat16", max_model_len=2048,
                      enforce_eager=True)
        else:
            llm = LLM(model=args.model, trust_remote_code=True,
                      dtype="bfloat16", max_model_len=2048,
                      enforce_eager=True,
                      enable_lora=True, max_lora_rank=64)
            llm.get_tokenizer().lora_request = None  # placeholder
        for i, p in enumerate(prompts):
            vllm_ids = vllm_generate(llm, tok, p, args.max_new_tokens, sp)
            rec = compare(f"{arm}_{i}", hf_results[arm][i], vllm_ids)
            out.append(rec)
            print(json.dumps(rec, ensure_ascii=False), flush=True)
        del llm
        torch.cuda.empty_cache()

    # summary
    for arm in hf_results:
        arm_recs = [r for r in out if r["name"].startswith(f"{arm}_")]
        exact = sum(1 for r in arm_recs if r["exact"])
        avg_match = sum(r["match_len"] for r in arm_recs) / len(arm_recs)
        print(json.dumps({"summary": True, "arm": arm, "n": len(arm_recs),
                          "exact": exact, "avg_match_len": avg_match},
                         ensure_ascii=False), flush=True)
    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
