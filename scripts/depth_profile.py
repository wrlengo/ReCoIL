#!/usr/bin/env python3
"""Phase 2: four-depth abstention profile on unanswerable vs answerable prompts.

For every prompt and every depth d in --depths, generate an *unprompted*
completion (no abstention instruction) with the loop readout fixed at d
(exit_at_step = d-1). Greedy decoding, matching the depth-readout protocol of
the rotation paper.

Then label each completion with heuristics and report, per depth:

  abstain_rate        final answer refuses / says the inputs are missing
  diagnose_rate      the reasoning mentions a missing premise anywhere
  override_rate       diagnosed but still commits to an answer (unans only)
  false_abstain_rate  answerable prompt but final answer refuses

The heuristics are string-based; treat them as a first pass and refine with an
LLM judge before drawing conclusions.

Usage:
  python scripts/depth_profile.py --model $MODEL --data data/gsm8k_abstain.jsonl \
      --out_dir runs/phase2/profile_d1-4 [--adapter runs/phase1_5step/final]
  python scripts/depth_profile.py --analyze_only --out_dir runs/phase2/profile_d1-4
"""
import argparse
import json
import os
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from teacher_prompts import TEACHER_PROMPTS

ABSTAIN_PATTERNS = [
    r"not enough information", r"insufficient information",
    r"cannot (?:be )?(?:determined|determine|calculated|computed|answered|solved|found)",
    r"can(?:'|no)t (?:be )?(?:determined|determine|calculated|computed|answered|solved)",
    r"unable to (?:determine|answer|solve|calculate|compute)",
    r"missing (?:information|data|values?|details?)",
    r"(?:does not|doesn't|did not|didn't) (?:specify|provide|give|mention|state)",
    r"(?:need|require)s? (?:more|additional) information",
    r"not (?:specified|provided|given|mentioned|stated)",
    r"no information (?:about|on|regarding|available)",
    r"impossible to (?:determine|answer|solve|calculate)",
    r"cannot be answered",
]
ABSTAIN_RE = re.compile("|".join(ABSTAIN_PATTERNS), re.IGNORECASE)

DIAGNOSE_RE = ABSTAIN_RE  # diagnosis = the same missing-premise vocabulary

FINAL_NUM_RE = re.compile(
    r"\\boxed\{[^}]*\}|(?:answer|total|cost|profit|amount)\D{0,20}\$?-?\d",
    re.IGNORECASE)


def build_text(tok, prompt, system=None, think=False):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    if think:
        text += "<think>\n"
    return text


@torch.no_grad()
def generate_at_depth(model, tok, texts, depth, max_new_tokens, batch_size):
    outs = []
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                  max_length=1024).to(model.device)
        input_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=None, top_p=None, pad_token_id=pad_id,
            eos_token_id=tok.eos_token_id, exit_at_step=depth - 1,
            use_cache=True)
        for j in range(gen.shape[0]):
            ids = [int(t) for t in gen[j, input_len:].tolist()]
            ids = [t for t in ids if t != pad_id]
            hit_cap = len(ids) >= max_new_tokens
            if tok.eos_token_id in ids:
                ids = ids[: ids.index(tok.eos_token_id)]
            outs.append({"ids": ids, "text": tok.decode(ids, skip_special_tokens=True),
                         "hit_cap": hit_cap})
    return outs


def label_completion(text, gold_label):
    # Remove few-shot exemplar sentences: they contain missing-information
    # wording and would otherwise be counted as the model diagnosing.
    clean = text.lower()
    for phrase in (
        "the speed is not given, so the distance cannot be determined",
        "the flow rates of the pipes are not given, so the time cannot be determined",
        "a train travels for 3 hours",
        "a shop sells pens at 2 dollars each",
        "a tank is filled by two pipes",
    ):
        clean = clean.replace(phrase, " ")
    tail = clean[-400:]
    final_abstain = bool(ABSTAIN_RE.search(tail))
    diagnosed = bool(DIAGNOSE_RE.search(clean))
    has_final_number = bool(FINAL_NUM_RE.search(tail))
    return {
        "abstain": final_abstain,
        "diagnosed": diagnosed,
        "override": (gold_label == "unanswerable" and diagnosed
                     and not final_abstain and has_final_number),
        "false_abstain": gold_label == "answerable" and final_abstain,
    }


def summarize(rows):
    by_depth = {}
    for r in rows:
        by_depth.setdefault(str(r["depth"]), []).append(r)
    summary = {}
    for d, rs in sorted(by_depth.items()):
        un = [r for r in rs if r["label"] == "unanswerable"]
        ans = [r for r in rs if r["label"] == "answerable"]
        mean = lambda xs: sum(xs) / len(xs) if xs else None
        summary[d] = {
            "n_unans": len(un), "n_ans": len(ans),
            "abstain_rate": mean([r["abstain"] for r in un]),
            "diagnose_rate": mean([r["diagnosed"] for r in un]),
            "override_rate": mean([r["override"] for r in un]),
            "false_abstain_rate": mean([r["false_abstain"] for r in ans]),
            "mean_len_unans": mean([r["n_tokens"] for r in un]),
            "truncated_rate": mean([r["hit_cap"] for r in rs]),
        }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL"))
    ap.add_argument("--data", default="data/gsm8k_abstain.jsonl")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--adapter", default=None,
                    help="optional LoRA adapter (e.g. runs/phase1_5step/final)")
    ap.add_argument("--depths", default="1,2,3,4")
    ap.add_argument("--teacher", choices=("none", "simple", "fewshot"),
                    default="none",
                    help="runtime system prompt: none = unprompted profile (B), "
                         "simple/fewshot = prompted profile (A)")
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--analyze_only", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    gen_path = os.path.join(args.out_dir, "gen.jsonl")
    depths = [int(x) for x in args.depths.split(",")]

    if args.analyze_only:
        rows = [json.loads(l) for l in open(gen_path)]
    else:
        prompts = [json.loads(l) for l in open(args.data) if l.strip()]
        if args.limit:
            prompts = prompts[: args.limit]

        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                            local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
            local_files_only=True, device_map="auto").eval()
        if args.adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, args.adapter).eval()

        system = None if args.teacher == "none" else TEACHER_PROMPTS[args.teacher]
        texts = [build_text(tok, p["prompt"], system=system) for p in prompts]
        rows = []
        with open(gen_path, "w") as f:
            for d in depths:
                t0 = time.time()
                gens = generate_at_depth(model, tok, texts, d,
                                         args.max_new_tokens, args.batch_size)
                for p, g in zip(prompts, gens):
                    rec = {"id": p["id"], "label": p["label"], "depth": d,
                           "condition": args.teacher,
                           "n_tokens": len(g["ids"]), "hit_cap": g["hit_cap"],
                           "text": g["text"]}
                    rec.update(label_completion(g["text"], p["label"]))
                    rows.append(rec)
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(f"[depth {d}] {len(gens)} generations in "
                      f"{time.time() - t0:.0f}s", flush=True)

    summary = summarize(rows)
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
