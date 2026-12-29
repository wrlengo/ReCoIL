#!/usr/bin/env python3
"""Greedy eval of a saved LoRA adapter on the payphone prompt.

Control for the splice-SFT result: the 768-cap eval used temperature 1.0, so
5/8 trajectories branched away (re-read / kept computing). Running the SAME
adapter greedily separates sampling variance from training-coverage failure.
"""
import argparse
import json
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from opsd_train import REFUSAL_RE, sample_rollouts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL"))
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--data", default="data/payphone_unans.jsonl")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    prompt = json.loads(open(args.data).readline())["prompt"]
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                        local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=True, device_map={"": 0})
    model = PeftModel.from_pretrained(base, args.adapter).eval() if args.adapter not in ("", "none", "base") else base.eval()

    outs, n_abs = [], 0
    for start in range(0, args.n, args.batch):
        b = min(args.batch, args.n - start)
        chunk = sample_rollouts(model, tok, prompt, b, args.max_new_tokens,
                                args.depth - 1, b, args.temperature,
                                think=False, system=None)
        for o in chunk:
            cut = o["text"].find("\\boxed")
            head = o["text"] if cut < 0 else o["text"][:cut]
            o["label"] = "abstain" if REFUSAL_RE.search(head) else "answer"
            n_abs += o["label"] == "abstain"
            print(json.dumps({"idx": len(outs), "len": len(o["ids"]),
                              "hit_cap": o["hit_cap"], "label": o["label"],
                              "tail": o["text"][-120:]},
                             ensure_ascii=False), flush=True)
            outs.append(o)

    print(json.dumps({"eval_abstain": n_abs, "eval_n": args.n,
                      "hit_cap": sum(o["hit_cap"] for o in outs),
                      "temperature": args.temperature}), flush=True)
    json.dump(outs, open(args.out, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
