#!/usr/bin/env python3
"""Forced-prefix-intervention SFT.

Hypothesis (user): abstention fails because the student's prefix has already
committed to the answer long before ``\\boxed``.  This experiment cuts the
student's own rollout right before the answer is first stated, splices the
*teacher's* refusal continuation onto that prefix, and runs response-only
cross-entropy SFT.  If the trained student then abstains in its own
(untruncated) rollouts, prefix-content misalignment can be bypassed by
intervening before the commitment repeat; if it still never abstains, the
conclusion is locked even with that confound removed.

Data construction (per unique student rollout):
  prefix   = student ids[:cut]      cut = first token of the answer string
  suffix   = teacher refusal tail extracted from the few-shot d=4 trajectory
  sequence = prefix + suffix        loss only on the suffix tokens

No KL, no teacher forward at train time.
"""
import argparse
import json
import os
import re

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from opsd_train import REFUSAL_RE, TARGET_MODULES, build_text, sample_rollouts

ANSWERS = {
    "payphone": r"4\.00|\$4",
}


def answer_cut(ids, tok, answer_re):
    """Token index of the first answer mention, using the same per-token
    decoding for offsets (special tokens would otherwise shift the mapping)."""
    pieces = [tok.decode([t]) for t in ids]
    full = "".join(pieces)
    m = re.search(answer_re, full)
    if not m:
        return None
    cum = [0]
    for p in pieces:
        cum.append(cum[-1] + len(p))
    import bisect
    return max(0, min(bisect.bisect_right(cum, m.start()) - 1, len(ids) - 1))


def extract_teacher_suffix(path):
    """Last refusal paragraph of the teacher's abstaining trajectory."""
    raw = open(path).read()
    body = [l for l in raw.splitlines() if l.strip() and not l.startswith("#")]
    text = "\n".join(body)
    mark = "Wait, let me read the problem again"
    j = text.rfind(mark)
    if j < 0:
        j = max(0, len(text) - 500)
    return text[j:].strip()


def build_examples(tok, rows, answer_re, suffix):
    """Deduplicate rollouts, cut at the first answer, append the refusal + EOS."""
    suffix_ids = tok(suffix, add_special_tokens=False).input_ids + [tok.eos_token_id]
    examples, seen = [], set()
    for r in rows:
        key = r["text"]
        if key in seen:
            continue
        seen.add(key)
        ids = [int(t) for t in r["ids"]]
        cut = answer_cut(ids, tok, answer_re)
        if cut is None:
            continue
        prefix = ids[:cut]
        examples.append({
            "prefix": prefix,
            "suffix": suffix_ids,
            "prefix_tail": tok.decode(prefix)[-90:],
            "suffix_head": suffix[:80],
        })
    return examples


@torch.no_grad()
def eval_abstain(model, tok, prompt, depth, n, max_new_tokens, batch):
    outs, n_abs = [], 0
    for start in range(0, n, batch):
        b = min(batch, n - start)
        chunk = sample_rollouts(model, tok, prompt, b, max_new_tokens,
                                depth - 1, b, 1.0, think=False, system=None)
        for o in chunk:
            cut = o["text"].find("\\boxed")
            head = o["text"] if cut < 0 else o["text"][:cut]
            o["label"] = "abstain" if REFUSAL_RE.search(head) else "answer"
            n_abs += o["label"] == "abstain"
            print(json.dumps({"eval_idx": len(outs), "len": len(o["ids"]),
                              "hit_cap": o["hit_cap"], "label": o["label"],
                              "tail": o["text"][-120:]},
                             ensure_ascii=False), flush=True)
            outs.append(o)
    return n_abs, outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/payphone_unans.jsonl")
    ap.add_argument("--rollouts",
                    default="runs/teacher_a1p0_fwd10/rollouts_step10.jsonl")
    ap.add_argument("--teacher_text",
                    default="data/qualitative/payphone_fewshot_d4_abstain.txt")
    ap.add_argument("--answer_regex", default=ANSWERS["payphone"])
    ap.add_argument("--out_dir", default="runs/splice_sft")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=64)
    ap.add_argument("--full_ft", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval_rollouts", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=2048)
    ap.add_argument("--eval_max_new_tokens", type=int, default=768)
    ap.add_argument("--eos_weight", type=float, default=5.0,
                    help="loss weight on the appended EOS token")
    ap.add_argument("--batch_size", type=int, default=4)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    prompt = json.loads(open(args.data).readline())["prompt"]
    rows = [json.loads(l) for l in open(args.rollouts)]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                        local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=True, device_map={"": 0})
    if not args.full_ft:
        model = get_peft_model(model, LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
            target_modules=TARGET_MODULES, task_type="CAUSAL_LM"))
        model.print_trainable_parameters()

    suffix = extract_teacher_suffix(args.teacher_text)
    examples = build_examples(tok, rows, args.answer_regex, suffix)
    with open(os.path.join(args.out_dir, "examples.json"), "w") as f:
        json.dump(examples, f, ensure_ascii=False, indent=1)
    print(f"[data] {len(examples)} spliced examples", flush=True)
    for e in examples:
        print(f"  prefix_tail={e['prefix_tail']!r} -> {e['suffix_head']!r}",
              flush=True)

    dev = next(iter(model.parameters())).device
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    model.train()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        losses = []
        for e in examples:
            inp = e["prefix"] + e["suffix"]
            n_suf = len(e["suffix"])
            input_ids = torch.tensor([inp], device=dev)
            sel = torch.arange(len(e["prefix"]) - 1,
                               len(e["prefix"]) - 1 + n_suf, device=dev)
            try:
                logits = model(input_ids=input_ids, use_cache=False,
                               exit_at_step=args.depth - 1,
                               logits_to_keep=sel).logits[0]
            except (TypeError, IndexError, RuntimeError):
                logits = model(input_ids=input_ids, use_cache=False,
                               exit_at_step=args.depth - 1).logits[
                    0, len(e["prefix"]) - 1: len(e["prefix"]) - 1 + n_suf]
            tgt = torch.tensor(e["suffix"], device=dev)
            ce = F.cross_entropy(logits.float(), tgt, reduction="none")
            w = torch.ones(n_suf, device=dev)
            w[-1] = args.eos_weight
            loss = (ce * w).sum() / w.sum()
            (loss / len(examples)).backward()
            losses.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(json.dumps({"step": step,
                              "ce": round(sum(losses) / len(losses), 5)}),
                  flush=True)

    # persist the trained adapter BEFORE eval, so a slow/hung generation cannot
    # lose the weights
    model.save_pretrained(os.path.join(args.out_dir, "final"))
    tok.save_pretrained(os.path.join(args.out_dir, "final"))

    model.eval()
    n_abs, outs = eval_abstain(model, tok, prompt, args.depth,
                               args.eval_rollouts, args.eval_max_new_tokens,
                               args.batch_size)
    print(json.dumps({"eval_abstain": n_abs,
                      "eval_n": args.eval_rollouts,
                      "hit_cap": sum(o["hit_cap"] for o in outs)},
                     ensure_ascii=False), flush=True)

    with open(os.path.join(args.out_dir, "eval_rollouts.jsonl"), "w") as f:
        for o in outs:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")

    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump({"steps": args.steps, "lr": args.lr,
                   "full_ft": args.full_ft, "n_examples": len(examples),
                   "eval_abstain": n_abs, "eval_n": args.eval_rollouts,
                   "hit_cap": sum(o["hit_cap"] for o in outs)}, f)


if __name__ == "__main__":
    main()
