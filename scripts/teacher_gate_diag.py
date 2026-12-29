#!/usr/bin/env python3
"""A diagnostic (not a training method): how much total probability does the
teacher put on abstention-opening tokens across the *student's own* prefixes?

For one rollout we feed the teacher ``teacher_prefix + student_completion`` and
read the next-token distribution at every completion position.  The gate
``w_t`` is the teacher's probability mass on the abstention-opening token set at
position ``t``; we report ``sum_t w_t`` over the whole rollout, its maximum and
the position of the maximum, plus the sum restricted to the teacher-prefix span
(first ``--span`` tokens) for comparability with the scope experiments.

If ``sum_t w_t`` is ~0 on every rollout, then no student prefix is
teacher-qualified for abstention and the boundary is pinned without training.
"""
import argparse
import json
import os

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from teacher_probe import DEFAULT_ABSTAIN_IDS, build_text
from teacher_prompts import TEACHER_PROMPTS


def pick_device():
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


@torch.no_grad()
def gate_profile(model, full_ids, prefix_len, depth, abstain_ids, chunk=256):
    """Return per-position teacher abstain mass over the completion.

    Position ``p`` predicts the token at ``p+1``; the T positions that predict
    the T completion tokens are ``prefix_len-1 .. prefix_len+T-2``.
    """
    dev = next(iter(model.parameters())).device
    T = len(full_ids) - prefix_len
    input_ids = torch.tensor([full_ids], device=dev)
    sel = torch.arange(prefix_len - 1, prefix_len - 1 + T, device=dev)
    try:
        out = model(input_ids=input_ids, use_cache=False,
                    exit_at_step=depth - 1, logits_to_keep=sel)
        logits = out.logits[0]  # [T, V]
    except (TypeError, IndexError, RuntimeError):
        out = model(input_ids=input_ids, use_cache=False,
                    exit_at_step=depth - 1)
        logits = out.logits[0, prefix_len - 1: prefix_len - 1 + T]
    w = torch.zeros(T)
    for i in range(0, T, chunk):
        j = min(i + chunk, T)
        logp = F.log_softmax(logits[i:j].float(), dim=-1)
        w[i:j] = logp[:, abstain_ids].exp().sum(-1).cpu()
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL"))
    ap.add_argument("--data", default="data/payphone_unans.jsonl")
    ap.add_argument("--rollouts",
                    default="runs/teacher_a1p0_fwd10/rollouts_step10.jsonl")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--teacher", default="fewshot")
    ap.add_argument("--span", type=int, default=528)
    ap.add_argument("--abstain_ids", default=",".join(map(str, DEFAULT_ABSTAIN_IDS)))
    ap.add_argument("--out", default="runs/teacher_gate_diag_step10.jsonl")
    args = ap.parse_args()

    abstain_ids = [int(x) for x in args.abstain_ids.split(",")]
    prompt = json.loads(open(args.data).readline())["prompt"]
    rows = [json.loads(l) for l in open(args.rollouts)]

    dev, dtype = pick_device()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                        local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, trust_remote_code=True,
        local_files_only=True).to(dev).eval()

    t_prefix = tok(build_text(tok, prompt, system=TEACHER_PROMPTS[args.teacher]),
                   add_special_tokens=False).input_ids

    records = []
    for idx, row in enumerate(rows):
        comp = [int(t) for t in row["ids"]]
        w = gate_profile(model, t_prefix + comp, len(t_prefix), args.depth,
                         abstain_ids)
        total = float(w.sum())
        rec = {
            "rollout": idx, "T": len(comp),
            "sum_w": round(total, 8),
            "sum_w_first_span": round(float(w[: args.span].sum()), 8),
            "max_w": round(float(w.max()), 6),
            "argmax_pos": int(w.argmax()),
            "argmax_token": tok.decode([comp[int(w.argmax())]])
            if int(w.argmax()) < len(comp) else None,
            "n_pos_w_gt_1e-6": int((w > 1e-6).sum()),
        }
        records.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    uniq = {tuple(r["ids"]) for r in rows}
    tot = sum(r["sum_w"] for r in records)
    print("\n=== summary ===")
    print(f"rollouts={len(records)} unique={len(uniq)}")
    print(f"sum_w_total={tot:.6f}")
    print(f"sum_w_per_rollout={[r['sum_w'] for r in records]}")
    print(f"max_w_per_rollout={[r['max_w'] for r in records]}")


if __name__ == "__main__":
    main()
