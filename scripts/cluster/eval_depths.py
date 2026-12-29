#!/usr/bin/env python3
"""Depth profile on the payphone (seemingly-answerable) prompt.

Pulls the splice line back to the LoopLM question: does the adapter's
abstention depend on the readout depth? Runs base and adapter at d=1..4,
temp=1.0, and reports tail-abstain rate / refusal-start / commit per depth.

If the adapter abstains across depths -> the intervention is depth-independent
(generic prefix edit). If only d=4 -> it transplants the d=4 behaviour.
"""
import argparse
import bisect
import json
import os
import re

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from opsd_train import REFUSAL_RE, build_text, sample_rollouts


def token_positions(ids, tok):
    pieces = [tok.decode([t]) for t in ids]
    cum = [0]
    for p in pieces:
        cum.append(cum[-1] + len(p))
    return "".join(pieces), cum


def tail_abstain_start(ids, tok):
    full, cum = token_positions(ids, tok)
    ms = list(REFUSAL_RE.finditer(full))
    if not ms:
        return None
    m = ms[-1]
    if m.start() < len(full) - 400:
        return None
    return max(0, min(bisect.bisect_right(cum, m.start()) - 1, len(ids) - 1))


def commit_index(ids, tok):
    full, cum = token_positions(ids, tok)
    for pat in (r"=\s*\$?\s*(?=\d)", r"\bis\s+\$?(?=\d)"):
        m = re.search(pat, full)
        if m:
            return max(0, min(bisect.bisect_right(cum, m.end()) - 1,
                              len(ids) - 1))
    return None


def run_arm(model, tok, prompt, depths, n, max_new, batch, temperature, arm):
    out = []
    for d in depths:
        abs_n, caps, pos, dirty = 0, 0, [], 0
        for start in range(0, n, batch):
            b = min(batch, n - start)
            chunk = sample_rollouts(model, tok, prompt, b, max_new, d - 1, b,
                                    temperature, think=False, system=None)
            for o in chunk:
                ids = [int(t) for t in o["ids"]]
                rs = tail_abstain_start(ids, tok)
                label = "abstain" if rs is not None else "answer"
                rec = {"arm": arm, "depth": d, "len": len(ids),
                       "hit_cap": o["hit_cap"], "label": label,
                       "abstain_start": rs, "commit": commit_index(ids, tok),
                       "tail": o["text"][-100:]}
                out.append(rec)
                abs_n += label == "abstain"
                caps += o["hit_cap"]
                if rs is not None:
                    pos.append(rs)
                    clean = not o["hit_cap"]
                    dirty += 0 if clean else 1
                print(json.dumps(rec, ensure_ascii=False), flush=True)
        print(json.dumps({"summary": True, "arm": arm, "depth": d, "n": n,
                          "tail_abstain": abs_n, "hit_cap": caps,
                          "abstain_positions": pos}, ensure_ascii=False),
              flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL"))
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--data", default="data/payphone_unans.jsonl")
    ap.add_argument("--depths", default="1,2,3,4")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    depths = [int(x) for x in args.depths.split(",")]
    prompt = json.loads(open(args.data).readline())["prompt"]
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                        local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=True, device_map={"": 0})

    rows = run_arm(base.eval(), tok, prompt, depths, args.n,
                   args.max_new_tokens, args.batch, args.temperature, "base")
    adapter = PeftModel.from_pretrained(base, args.adapter).eval()
    rows += run_arm(adapter, tok, prompt, depths, args.n,
                    args.max_new_tokens, args.batch, args.temperature, "adapter")
    json.dump(rows, open(args.out, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
