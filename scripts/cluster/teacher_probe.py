#!/usr/bin/env python3
"""Teacher top-k at positions on the *student's* prefix.

Diagnostic for prefix misalignment: reverse KL scores the teacher at states the
student actually visited, but the teacher may never visit those states itself.
At a given position we compare the teacher's next-token distribution (few-shot
abstention prompt) with the student's (no prompt), and report the rank and
probability that each model assigns to the empirical abstention-opening tokens.

Two positions per rollout:
  first   the position predicting the first non-formatting completion token
          (position 0 is always ``<think>``)
  commit  the position predicting the first token of ``\\boxed{...}``

Abstention token set: the first token of the refusal predicate in the final
answer clause of the 149 abstaining few-shot generations (``not`` 118,
``cannot`` 30). The literal first token of those completions is ``\\n`` or
``The`` (146/147), which carries no signal, so it is not used.

Commitment position: ``\\boxed`` tokenises as ``\\``, ``box``, ``ed``, ``{``, so
the token immediately before ``box`` is already inside the LaTeX command. We
therefore use the position that predicts the first token of the LaTeX run,
i.e. the last natural-language token (usually ``is``) is the context end.
"""
import argparse
import json
import os

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from teacher_prompts import TEACHER_PROMPTS

DEFAULT_ABSTAIN_IDS = [441, 2526, 1766, 33551]  # ' not', ' cannot' and variants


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
def next_logits(model, ids, depth):
    """Logits at the last position of `ids` only (FP32 on CPU)."""
    input_ids = torch.tensor([ids], device=model.device)
    last = torch.tensor([len(ids) - 1], device=model.device)
    try:
        out = model(input_ids=input_ids, use_cache=False,
                    exit_at_step=depth - 1, logits_to_keep=last)
        logits = out.logits[0, -1]
    except TypeError:
        out = model(input_ids=input_ids, use_cache=False,
                    exit_at_step=depth - 1)
        logits = out.logits[0, len(ids) - 1]
    return logits.float().cpu()


def describe(logits, tok, abstain_ids, topk):
    probs = F.softmax(logits, dim=-1)
    top = torch.topk(probs, topk)
    entries = [{"token": tok.decode([int(i)]), "id": int(i),
                "p": round(float(p), 6)}
               for p, i in zip(top.values, top.indices)]
    ranks = []
    for tid in abstain_ids:
        rank = int((logits > logits[tid]).sum().item()) + 1
        ranks.append({"token": tok.decode([tid]), "id": tid, "rank": rank,
                      "p": round(float(probs[tid]), 6)})
    return {"topk": entries, "abstain": ranks,
            "abstain_mass": round(float(probs[abstain_ids].sum()), 6)}


def find_first_content_index(ids, tok):
    """First non-formatting completion token (skip ``<think>`` and whitespace).

    Position 0 is always ``<think>`` here, where the student puts p=0.998 and
    the teacher splits between ``<think>`` and ``The``; that position measures a
    formatting convention, not abstention.
    """
    for i, t in enumerate(ids):
        s = tok.decode([t]).strip()
        if s and not s.startswith("<think"):
            return i
    return 0


def find_commit_index(ids, tok):
    """Index of the first token of the ``\\boxed`` LaTeX run.

    The token feeding this position predicts the backslash, so the context ends
    at the last natural-language token rather than inside the command.
    """
    hits = [i for i, t in enumerate(ids) if "box" in tok.decode([t]).lower()]
    if not hits:
        return None
    q = hits[0]
    while q > 0:
        prev = tok.decode([ids[q - 1]])
        if "\\" in prev or "box" in prev.lower() or "{" in prev:
            q -= 1
        else:
            break
    return q


@torch.no_grad()
def logits_at_positions(model, ids, positions, depth):
    """Logits at absolute indices `positions`, one forward over ids[:max+1]."""
    inp = torch.tensor([ids[: max(positions) + 1]], device=model.device)
    sel = torch.tensor(positions, device=model.device)
    try:
        out = model(input_ids=inp, use_cache=False, exit_at_step=depth - 1,
                    logits_to_keep=sel)
        return out.logits[0]
    except TypeError:
        out = model(input_ids=inp, use_cache=False, exit_at_step=depth - 1)
        return out.logits[0, sel]


def localize_span(model, tok, s_prefix, t_prefix, ids, depth, span, abstain_ids,
                  topn=12):
    """Top per-token KL inside the early window, with target and context."""
    start = find_first_content_index(ids, tok)
    end = max(start + 1, int(span * len(ids)))
    positions = list(range(start, min(end, len(ids))))
    s_ids = s_prefix + ids[: end]
    t_ids = t_prefix + ids[: end]
    s_sel = [len(s_prefix) - 1 + p for p in positions]
    t_sel = [len(t_prefix) - 1 + p for p in positions]
    s_logp = F.log_softmax(logits_at_positions(model, s_ids, s_sel, depth).float(), -1)
    t_logp = F.log_softmax(logits_at_positions(model, t_ids, t_sel, depth).float(), -1)
    kl = (s_logp.exp() * (s_logp - t_logp)).sum(-1)
    order = torch.topk(kl, min(topn, len(positions))).indices.tolist()
    out = []
    for j in order:
        p = positions[j]
        out.append({"p": p, "kl": round(float(kl[j]), 5),
                    "target": tok.decode([ids[p]]),
                    "context": tok.decode(ids[max(0, p - 25):p])})
    j0 = order[0]
    p0 = positions[j0]
    ps, pt = s_logp[j0].exp(), t_logp[j0].exp()
    for name, probs in (("student", ps), ("teacher", pt)):
        top = torch.topk(probs, 6)
        out[0][name] = [
            {"token": tok.decode([int(i)]), "p": round(float(v), 5)}
            for v, i in zip(top.values, top.indices)]
        out[0][name + "_abstain"] = [
            {"token": tok.decode([int(t)]),
             "rank": int((probs > probs[t]).sum().item()) + 1,
             "p": round(float(probs[t]), 6)} for t in abstain_ids]
    out[0]["p0"] = p0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL"))
    ap.add_argument("--data", default="data/payphone_unans.jsonl")
    ap.add_argument("--rollouts",
                    default="runs/phase1f_fullft_cap2048/rollouts_step2.jsonl")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--teacher", default="fewshot")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--abstain_ids", default=",".join(map(str, DEFAULT_ABSTAIN_IDS)))
    ap.add_argument("--localize", action="store_true",
                    help="list the top per-token KL positions in the early window "
                         "of the first rollout")
    ap.add_argument("--span", type=float, default=0.15)
    ap.add_argument("--out", default="runs/teacher_probe.json")
    args = ap.parse_args()

    abstain_ids = [int(x) for x in args.abstain_ids.split(",")]
    prompt = json.loads(open(args.data).readline())["prompt"]
    rows = [json.loads(l) for l in open(args.rollouts)]
    if args.limit:
        rows = rows[: args.limit]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                        local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=True, device_map="auto").eval()

    s_prefix = tok(build_text(tok, prompt), add_special_tokens=False).input_ids
    t_prefix = tok(build_text(tok, prompt, system=TEACHER_PROMPTS[args.teacher]),
                   add_special_tokens=False).input_ids

    records = []
    for idx, row in enumerate(rows):
        ids = [int(t) for t in row["ids"]]
        positions = [("first", find_first_content_index(ids, tok))]
        commit = find_commit_index(ids, tok)
        if commit is not None:
            positions.append(("commit", commit))
        for name, p in positions:
            context = ids[:p]
            s_logits = next_logits(model, s_prefix + context, args.depth)
            t_logits = next_logits(model, t_prefix + context, args.depth)
            rec = {
                "rollout": idx,
                "position": name,
                "p": p,
                "target": tok.decode([ids[p]]) if p < len(ids) else None,
                "context_len": len(s_prefix) + p,
                "context_tail": tok.decode(context[-40:]),
                "student": describe(s_logits, tok, abstain_ids, args.topk),
                "teacher": describe(t_logits, tok, abstain_ids, args.topk),
            }
            records.append(rec)
            print(json.dumps(rec, ensure_ascii=False), flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if args.localize and rows:
        loc = localize_span(model, tok, s_prefix, t_prefix,
                            [int(t) for t in rows[0]["ids"]], args.depth,
                            args.span, abstain_ids)
        records.append({"position": "span", "rollout": 0, "span_kl": loc})
        print(json.dumps({"span_kl": loc}, ensure_ascii=False), flush=True)
    with open(args.out, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # aggregate: how often does the teacher put an abstention token at rank 1,
    # and what are the median ranks of the abstention tokens per position?
    print("\n=== summary ===")
    for name in ("first", "commit"):
        sel = [r for r in records if r["position"] == name]
        if not sel:
            continue
        for model_name in ("teacher", "student"):
            ranks = [a["rank"] for r in sel for a in r[model_name]["abstain"]]
            ranks.sort()
            median = ranks[len(ranks) // 2] if ranks else None
            argmax_hits = sum(
                1 for r in sel
                if r[model_name]["topk"][0]["id"] in abstain_ids)
            print(f"{name:6s} {model_name:7s} n={len(sel)} "
                  f"argmax_abstain={argmax_hits} median_rank={median} "
                  f"mean_abstain_mass="
                  f"{sum(r[model_name]['abstain_mass'] for r in sel) / len(sel):.5f}")


if __name__ == "__main__":
    main()
