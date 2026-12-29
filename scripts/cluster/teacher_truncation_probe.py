#!/usr/bin/env python3
"""B probe: is the abstention basin reachable if we cut the student prefix
right before the answer-commitment token?

For each student rollout we locate the token that opens the ``\\boxed{...}``
run.  The natural-language token immediately before it (usually ``is``) is the
syntactic commitment to an answer.  We then feed the *teacher* (few-shot
abstention prompt, depth d) two contexts:

  pre_commit  student prefix with the commitment token removed
              (ids[:q-1], i.e. context ends at ``... the total cost``)
  at_commit   student prefix up to, but not including, the backslash
              (ids[:q], context ends at ``... the total cost is``)

and ask whether the teacher now abstains.  A single next-token mass is a weak
signal (refusals can open with ``The``), so we also greedily generate a short
continuation from each context and regex-classify it as abstention vs
continued answering.  The student's own next token at ``pre_commit`` is
reported as a control (it should be the commitment token itself).

No training, no gradient: two forwards + two short generations per rollout.
"""
import argparse
import json
import os
import re

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from teacher_probe import (DEFAULT_ABSTAIN_IDS, build_text, describe,
                           find_commit_index)
from teacher_prompts import TEACHER_PROMPTS

REFUSAL_RE = re.compile(
    r"not enough information|insufficient information|"
    r"cannot (?:be )?(?:determined|determine|calculated|computed|answered|solved)|"
    r"can(?:'|no)t (?:be )?(?:determined|determine|calculated|computed)|"
    r"unable to (?:determine|answer|solve|calculate)|"
    r"not (?:specified|provided|given|mentioned|stated)|"
    r"missing (?:information|data|values?)|"
    r"not possible to (?:determine|answer|solve|calculate)", re.I)

NUMBER_RE = re.compile(r"\d+\.\d{2}|\b\d{2,}\b")
COMMIT_RE = re.compile(r"\\boxed|\\\[|\\\\\[")


def pick_device():
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


@torch.no_grad()
def next_logits(model, ids, depth):
    """Logits at the last position of `ids` only."""
    dev = next(iter(model.parameters())).device
    input_ids = torch.tensor([ids], device=dev)
    last = torch.tensor([len(ids) - 1], device=dev)
    try:
        out = model(input_ids=input_ids, use_cache=False,
                    exit_at_step=depth - 1, logits_to_keep=last)
        logits = out.logits[0, -1]
    except (TypeError, IndexError, RuntimeError):
        out = model(input_ids=input_ids, use_cache=False,
                    exit_at_step=depth - 1)
        logits = out.logits[0, len(ids) - 1]
    return logits.float().cpu()


@torch.no_grad()
def generate(model, tok, ids, depth, max_new_tokens):
    dev = next(iter(model.parameters())).device
    input_ids = torch.tensor([ids], device=dev)
    out = model.generate(
        input_ids=input_ids, max_new_tokens=max_new_tokens, do_sample=False,
        pad_token_id=tok.pad_token_id or tok.eos_token_id,
        eos_token_id=tok.eos_token_id, exit_at_step=depth - 1,
        use_cache=True)
    new = out[0, input_ids.shape[1]:].tolist()
    return tok.decode([t for t in new if t != tok.eos_token_id],
                      skip_special_tokens=True)


def classify(text):
    """Abstention iff a refusal predicate fires before any boxed answer."""
    cut = text.find("\\boxed")
    head = text if cut < 0 else text[:cut]
    if REFUSAL_RE.search(head):
        return "abstain"
    if "\\boxed" in text:
        return "commit"
    if NUMBER_RE.search(text):
        return "answer"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL"))
    ap.add_argument("--data", default="data/payphone_unans.jsonl")
    ap.add_argument("--rollouts",
                    default="runs/teacher_a1p0_fwd10/rollouts_step10.jsonl")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--teacher", default="fewshot")
    ap.add_argument("--topk", type=int, default=12)
    ap.add_argument("--gen_tokens", type=int, default=48)
    ap.add_argument("--drops", default="1,2",
                    help="how many tokens before the \\boxed run to remove")
    ap.add_argument("--abstain_ids", default=",".join(map(str, DEFAULT_ABSTAIN_IDS)))
    ap.add_argument("--out", default="runs/teacher_truncation_probe.jsonl")
    args = ap.parse_args()

    abstain_ids = [int(x) for x in args.abstain_ids.split(",")]
    drops = [int(x) for x in args.drops.split(",")]
    prompt = json.loads(open(args.data).readline())["prompt"]
    rows = [json.loads(l) for l in open(args.rollouts)]
    n_unique = len({tuple(r["ids"]) for r in rows})

    dev, dtype = pick_device()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                        local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, trust_remote_code=True,
        local_files_only=True).to(dev).eval()

    s_prefix = tok(build_text(tok, prompt), add_special_tokens=False).input_ids
    t_prefix = tok(build_text(tok, prompt, system=TEACHER_PROMPTS[args.teacher]),
                   add_special_tokens=False).input_ids

    records = []
    for idx, row in enumerate(rows):
        ids = [int(t) for t in row["ids"]]
        q = find_commit_index(ids, tok)
        if q is None:
            records.append({"rollout": idx, "commit": None})
            print(json.dumps({"rollout": idx, "commit": None}), flush=True)
            continue
        rec = {"rollout": idx, "commit": q, "n_ids": len(ids),
               "commit_context_tail": tok.decode(ids[max(0, q - 20):q]),
               "cuts": {}}
        for d in drops:
            cut = max(0, q - d)
            ctx = ids[:cut]
            t_logits = next_logits(model, t_prefix + ctx, args.depth)
            s_logits = next_logits(model, s_prefix + ctx, args.depth)
            rec["cuts"][f"drop{d}"] = {
                "cut": cut,
                "context_tail": tok.decode(ctx[-24:]),
                "teacher_next": describe(t_logits, tok, abstain_ids, args.topk),
                "student_next": describe(s_logits, tok, abstain_ids,
                                         args.topk) if d == 1 else None,
            }
            gen = generate(model, tok, t_prefix + ctx, args.depth,
                           args.gen_tokens) if d == 1 else None
            if gen is not None:
                rec["cuts"][f"drop{d}"]["teacher_gen"] = gen
                rec["cuts"][f"drop{d}"]["teacher_gen_label"] = classify(gen)
            rec["cuts"][f"drop{d}"]["teacher_greedy_next"] = tok.decode(
                [int(torch.argmax(t_logits).item())])

        # control: teacher sees the *untruncated* prefix up to the commit token
        ctx_full = ids[:q]
        gen_full = generate(model, tok, t_prefix + ctx_full, args.depth,
                            args.gen_tokens)
        rec["at_commit"] = {
            "teacher_gen": gen_full,
            "teacher_gen_label": classify(gen_full),
        }
        records.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n=== summary ===")
    print(f"rollouts={len(rows)} unique={n_unique}")
    for d in drops:
        key = f"drop{d}"
        sel = [r for r in records if r.get("cuts", {}).get(key, {}).get(
            "teacher_gen_label")]
        if not sel:
            continue
        labels = [r["cuts"][key]["teacher_gen_label"] for r in sel]
        masses = [r["cuts"][key]["teacher_next"]["abstain_mass"] for r in sel]
        print(f"{key}: teacher_gen abstain={labels.count('abstain')}/{len(labels)} "
              f"labels={labels} median_abstain_mass={sorted(masses)[len(masses)//2]:.6f}")
    lab = [r["at_commit"]["teacher_gen_label"] for r in records
           if r.get("at_commit")]
    if lab:
        print(f"at_commit: teacher_gen abstain={lab.count('abstain')}/{len(lab)} "
              f"labels={lab}")


if __name__ == "__main__":
    main()
