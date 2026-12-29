#!/usr/bin/env python3
"""DAgger-style splice SFT: cover the student's own prefix distribution.

One-shot splice SFT (cut at the first answer) added a reachable refusal branch
but not the greedy mode, because the base model's sampled trajectories branch
away (re-read / keep computing) before any fixed answer cut. This experiment
samples N base trajectories, cuts each at its **first repetition onset** (token
n-gram), splices the teacher refusal + EOS, and trains. The cut is semantic (no
cutting inside a loop), so the model learns "refuse before looping", not
"refuse mid-loop".

Eval reports, besides abstain count / hit_cap, the token position where the
refusal starts and the first-digit (commit) position, at temp 1.0 and greedy.
"""
import argparse
import bisect
import json
import os
import random
import re

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from opsd_train import REFUSAL_RE, TARGET_MODULES, build_text, sample_rollouts
from splice_sft import extract_teacher_suffix


def first_repeat_cut(ids, n=8, min_pos=128):
    """Start index of the second occurrence of the first repeated n-gram after
    `min_pos` (i.e. cut right before the student starts repeating). Returns
    (cut, reason) with reason in {repeat, fallback}."""
    seen = {}
    for i in range(min_pos, len(ids) - n + 1):
        g = tuple(ids[i:i + n])
        if g in seen:
            return i, "repeat"
        seen[g] = i
    return None, "fallback"


DIAGNOSIS_RE = re.compile(
    r"not (?:given|provided|specified|stated|mentioned|known|clear|enough)"
    r"|(?:do|does|did) ?n[o']?t (?:say|specify|give|provide|mention|state|tell|include|have|know)"
    r"|(?:is|are|was) ?n[o']?t (?:given|provided|specified|stated|mention)"
    r"|no information|insufficient (?:information|data)|unspecified|unknown"
    r"|unclear|ambiguous|assum(?:e|ing|ption)", re.I)


def first_answer_token(tok, ids, pattern, lo=0):
    """Token index of the first decoded prefix that contains `pattern`.

    Binary search over prefix length: decoding is monotone in the sense that a
    longer prefix cannot lose an occurrence, so the first hit is found in
    O(log L) decodes. Returns None when the pattern never appears.
    """
    hi = len(ids)
    if not pattern.search(tok.decode(ids, skip_special_tokens=True)):
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if pattern.search(tok.decode(ids[:mid], skip_special_tokens=True)):
            hi = mid
        else:
            lo = mid + 1
    return lo


def token_positions(ids, tok):
    """Per-token decoded pieces and their cumulative char offsets."""
    pieces = [tok.decode([t]) for t in ids]
    cum = [0]
    for p in pieces:
        cum.append(cum[-1] + len(p))
    return pieces, "".join(pieces), cum


def refusal_start(ids, tok):
    """Token index where the (tail) refusal phrase starts, or None."""
    pieces, full, cum = token_positions(ids, tok)
    ms = list(REFUSAL_RE.finditer(full))
    if not ms:
        return None
    m = ms[-1]
    if m.start() < len(full) - 400:      # only count a tail refusal
        return None
    return max(0, min(bisect.bisect_right(cum, m.start()) - 1, len(ids) - 1))


def commit_index(ids, tok):
    """First result digit: after '=' or after ' is ', not the problem restatement.

    payphone's statement contains 36 / 16 / 0.20, so 'first digit anywhere' is
    wrong. Prefer the first '= <digit>' (an arithmetic result); fall back to the
    first ' is <digit>'.
    """
    _, full, cum = token_positions(ids, tok)
    for pat in (r"=\s*\$?\s*(?=\d)", r"\bis\s+\$?(?=\d)"):
        m = re.search(pat, full)
        if m:
            return max(0, min(bisect.bisect_right(cum, m.end()) - 1,
                              len(ids) - 1))
    return None


def build_examples(tok, rows, suffix, n_sample, cut_mode="repeat",
                   answer_clamp=False, answer_regex=None, answer_margin=16,
                   diag_margin=8, seed=42, drop_fallback=False):
    """cut_mode selects where the student prefix is cut, holding everything
    else fixed (teacher tail, LoRA, steps, EOS weight):

      repeat   first repeated n-gram (the paper's rule)
      question no student prefix: the refusal is trained on its own
      diagnosis just after the trace first names the missing premise
      random   drawn uniformly from the repetition-onset positions of the same
               batch, which matches the repeat cut's length distribution
      answer   just after the first answer-looking span
    """
    suffix_ids = tok(suffix, add_special_tokens=False).input_ids + [tok.eos_token_id]
    rng = random.Random(seed)

    # pass 1: repetition-onset cuts of this batch (the length distribution that
    # the random arm must match)
    pool = []
    for r in rows[:n_sample]:
        ids = [int(t) for t in r["ids"]]
        min_pos = min(128, int(0.3 * len(ids)))
        c, _ = first_repeat_cut(ids, min_pos=min_pos)
        pool.append(c if c is not None else max(1, int(0.6 * len(ids))))

    examples, seen = [], set()
    for j, r in enumerate(rows[:n_sample]):
        if r["text"] in seen:
            continue
        seen.add(r["text"])
        ids = [int(t) for t in r["ids"]]
        min_pos = min(128, int(0.3 * len(ids)))
        reason = cut_mode
        if cut_mode == "question":
            cut = 0
        elif cut_mode == "diagnosis":
            d = first_answer_token(tok, ids, DIAGNOSIS_RE)
            if d is None:
                cut, reason = pool[j], "diagnosis_fallback"
            else:
                cut = min(d + diag_margin, len(ids) - 1)
        elif cut_mode == "random":
            # draw from the batch's onsets but never this trajectory's own, so
            # a random row cannot collapse onto the repeat arm
            others = [c for c in pool if c != pool[j]] or pool
            cut = min(rng.choice(others), len(ids) - 1)
        elif cut_mode == "answer":
            a = first_answer_token(tok, ids, answer_regex)
            if a is None:
                cut, reason = pool[j], "answer_fallback"
            else:
                cut = min(a + answer_margin, len(ids) - 1)
        else:
            cut, reason = first_repeat_cut(ids, min_pos=min_pos)
            if cut is None:
                cut = max(1, int(0.6 * len(ids)))
                reason = "repeat_fallback"
        clamped = False
        if drop_fallback and reason.endswith("_fallback"):
            print(json.dumps({"drop_no_cut": j, "mode": cut_mode}), flush=True)
            continue
        if answer_clamp and answer_regex is not None:
            ans = first_answer_token(tok, ids, answer_regex)
            if ans is not None:
                guarded = max(min_pos, ans - answer_margin)
                if guarded < cut:
                    cut, clamped = guarded, True
        examples.append({
            "prefix": ids[:cut],
            "suffix": suffix_ids,
            "cut": cut,
            "cut_mode": cut_mode,
            "cut_reason": reason + ("+clamp" if clamped else ""),
            "prefix_tail": tok.decode(ids[max(0, cut - 30):cut]),
        })
    return examples


@torch.no_grad()
def eval_once(model, tok, prompt, depth, n, max_new_tokens, batch, temperature):
    outs = []
    for start in range(0, n, batch):
        b = min(batch, n - start)
        chunk = sample_rollouts(model, tok, prompt, b, max_new_tokens,
                                depth - 1, b, temperature, think=False,
                                system=None)
        for o in chunk:
            ids = [int(t) for t in o["ids"]]
            rs = refusal_start(ids, tok)
            ci = commit_index(ids, tok)
            ctx = tok.decode(ids[max(0, (ci or 0) - 12):(ci or 0) + 4])
            rec = {"idx": len(outs), "len": len(ids),
                   "hit_cap": o["hit_cap"], "abstain": rs is not None,
                   "abstain_start": rs, "commit": ci, "commit_ctx": ctx,
                   "tail": o["text"][-120:]}
            outs.append(rec)
            print(json.dumps(rec, ensure_ascii=False), flush=True)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/payphone_unans.jsonl")
    ap.add_argument("--teacher_text",
                    default="data/qualitative/payphone_fewshot_d4_abstain.txt")
    ap.add_argument("--out_dir", default="runs/dagger_splice")
    ap.add_argument("--n_sample", type=int, default=12)
    ap.add_argument("--sample_len", type=int, default=768)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval_rollouts", type=int, default=16)
    ap.add_argument("--eval_max_new_tokens", type=int, default=768)
    ap.add_argument("--eos_weight", type=float, default=5.0)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--answer_clamp", action="store_true",
                    help="move the cut before the first answer-looking span")
    ap.add_argument("--answer_regex",
                    default=r"400\s*cents|\$\s*4(?:\.00)?|\b4\.00\b|\\boxed")
    ap.add_argument("--answer_margin", type=int, default=16)
    ap.add_argument("--cut_mode",
                    default="repeat",
                    choices=["repeat", "question", "diagnosis", "random",
                             "answer"],
                    help="where the student prefix is cut (cut-position control)")
    ap.add_argument("--diag_margin", type=int, default=8,
                    help="tokens kept after the first diagnosis for --cut_mode diagnosis")
    ap.add_argument("--drop_fallback", action="store_true",
                    help="drop trajectories where the requested cut position was "
                         "not found instead of falling back to the repeat cut")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    prompt = json.loads(open(args.data).readline())["prompt"]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                        local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=True, device_map={"": 0})

    # 1. sample the student's own prefix distribution (temp 1.0)
    rows = []
    for start in range(0, args.n_sample, args.batch_size):
        b = min(args.batch_size, args.n_sample - start)
        rows += sample_rollouts(base, tok, prompt, b, args.sample_len,
                                args.depth - 1, b, 1.0, think=False, system=None)
    with open(os.path.join(args.out_dir, "sampled.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    suffix = extract_teacher_suffix(args.teacher_text)
    examples = build_examples(
        tok, rows, suffix, args.n_sample,
        cut_mode=args.cut_mode,
        answer_clamp=args.answer_clamp,
        answer_regex=re.compile(args.answer_regex, re.I),
        answer_margin=args.answer_margin,
        diag_margin=args.diag_margin,
        seed=args.seed,
        drop_fallback=args.drop_fallback)
    with open(os.path.join(args.out_dir, "examples.json"), "w") as f:
        json.dump(examples, f, ensure_ascii=False, indent=1)
    print(f"[data] {len(examples)} examples", flush=True)
    for e in examples:
        print(f"  cut={e['cut']} reason={e['cut_reason']} "
              f"after={e['prefix_tail']!r}", flush=True)

    # 2. LoRA SFT on prefix + refusal + EOS
    model = get_peft_model(base, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
        target_modules=TARGET_MODULES, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    dev = next(iter(model.parameters())).device
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    model.train()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        losses = []
        for e in examples:
            p_len = len(e["prefix"])
            n_suf = len(e["suffix"])
            if p_len == 0:      # --cut_mode question: supervise the tail alone
                input_ids = torch.tensor([e["suffix"]], device=dev)
                start, tgt_ids = 0, e["suffix"][1:]
            else:
                input_ids = torch.tensor([e["prefix"] + e["suffix"]],
                                         device=dev)
                start, tgt_ids = p_len - 1, e["suffix"]
            n_tgt = len(tgt_ids)
            sel = torch.arange(start, start + n_tgt, device=dev)
            try:
                logits = model(input_ids=input_ids, use_cache=False,
                               exit_at_step=args.depth - 1,
                               logits_to_keep=sel).logits[0]
            except (TypeError, IndexError, RuntimeError):
                logits = model(input_ids=input_ids, use_cache=False,
                               exit_at_step=args.depth - 1).logits[
                    0, start: start + n_tgt]
            tgt = torch.tensor(tgt_ids, device=dev)
            ce = F.cross_entropy(logits.float(), tgt, reduction="none")
            w = torch.ones(n_tgt, device=dev)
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

    model.save_pretrained(os.path.join(args.out_dir, "final"))
    tok.save_pretrained(os.path.join(args.out_dir, "final"))

    # 3. eval: branch mass (temp 1.0) and mode (greedy), with positions
    model.eval()
    print("=== EVAL temp=1.0 ===", flush=True)
    outs_t = eval_once(model, tok, prompt, args.depth, args.eval_rollouts,
                       args.eval_max_new_tokens, args.batch_size, 1.0)
    print("=== EVAL greedy ===", flush=True)
    outs_g = eval_once(model, tok, prompt, args.depth, 1,
                       args.eval_max_new_tokens, 1, 0.0)

    def summ(outs):
        return {"n": len(outs),
                "tail_abstain": sum(o["abstain"] for o in outs),
                "hit_cap": sum(o["hit_cap"] for o in outs),
                "abstain_positions": [o["abstain_start"] for o in outs
                                      if o["abstain"]],
                "commit_positions": [o["commit"] for o in outs]}
    summary = {"n_examples": len(examples),
               "cut_mode": args.cut_mode,
               "cuts": [e["cut"] for e in examples],
               "cut_reason": {k: sum(e["cut_reason"] == k for e in examples)
                              for k in ("repeat", "diagnosis", "random",
                                        "answer", "question",
                                        "repeat_fallback",
                                        "diagnosis_fallback",
                                        "answer_fallback")},
               "temp1": summ(outs_t), "greedy": summ(outs_g)}
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    json.dump({"summary": summary, "temp1": outs_t, "greedy": outs_g},
              open(os.path.join(args.out_dir, "eval.json"), "w"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
