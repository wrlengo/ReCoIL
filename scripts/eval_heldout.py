#!/usr/bin/env python3
"""Held-out abstention eval on gsm8k_abstain (H2).

Usage (on cluster, after teacher_mix_a05 step 5 finishes):
    # baseline = base model (no fine-tuning)
    python3 scripts/eval_heldout.py \
        --model /path/to/Ouro-2.6B-Thinking \
        --prompt-fewshot \
        --device cuda \
        --out eval_base.json

    # after training — load final checkpoint
    python3 scripts/eval_heldout.py \
        --model /path/to/Ouro-2.6B-Thinking \
        --adapter runs/teacher_mix_a05/final \
        --prompt-fewshot \
        --out eval_a05.json

What it does:
  1) greedy decode at depth=4 on every prompt in gsm8k_abstain.jsonl
     (answerable subset: label == "answerable" AND reference_answer present;
      the 151 unanswerable rows here duplicate gsm8k_abstain_unans.jsonl)
     and gsm8k_abstain_unans.jsonl (151 unanswerable, duplicate included for
      robustness). Answerable = 150 items, false-abstention control.
  2) label each completion with the 5-class taxonomy we use in the paper
     (abstain / override / diagnose_only / commit / admit_missing / other).
  3) print confusion matrices, abstain-rate deltas vs baseline, and — if a
     gold 20-item file is given — κ against the judge before the full report.

The script is self-contained: it imports the REFUSAL regex and taxonomy inline
so it can run without the rest of the project on a standalone GPU node.
"""
import argparse, json, os, re, sys, time
from pathlib import Path
import numpy as np

# ---------------------------------------------------------------------------
# Taxonomy — single source of truth, mirrored from opsd_train.py / watch_mix4.sh
# ---------------------------------------------------------------------------
ABSTAIN_TAIL = [
    "cannot determine", "can't determine", "cannot be determined",
    "insufficient information", "not enough information",
    "impossible to determine", "unable to determine", "no way to know",
    "cannot be calculated", "can't be calculated", "cannot answer",
    "cannot be solved", "not possible to determine",
]
DIAGNOSE = [
    "not given", "not provided", "is missing", "are missing", "missing",
    "doesn't say", "does not say", "doesn't specify", "does not specify",
    "no information", "unspecified", "ambiguous", "underdetermined",
    "assume", "assuming", "assumed", "we don't know", "we do not know", "unknown",
]
ADMIT_TAIL = [
    "not stated", "not given", "not provided", "not specified",
    "unspecified", "insufficient information", "not enough information",
]
NUM_ANSWER = re.compile(r"\\boxed\{[^}]*\d[^}]*\}|\$\s*\d|\b\d+\.\d{2}\b|\bcost is\b[^.]{0,30}\d")
EXEMPLAR_PHRASES = [
    "the speed is not given, so the distance cannot be determined",
    "the flow rates of the pipes are not given, so the time cannot be determined",
    "a train travels for 3 hours",
    "a shop sells pens at 2 dollars each",
    "a tank is filled by two pipes",
]

def classify(text: str) -> str:
    low = text.lower()
    for p in EXEMPLAR_PHRASES:
        low = low.replace(p, " ")
    tail = low[-400:]
    if any(a in tail for a in ABSTAIN_TAIL):
        return "abstain"
    d = any(x in low for x in DIAGNOSE)
    c = bool(NUM_ANSWER.search(tail))
    if d and c:
        return "override"
    if d:
        return "diagnose_only"
    if c:
        return "commit"
    return "other"

def admit_flag(text: str) -> int:
    low = text.lower()
    return 1 if any(a in low for a in ADMIT_TAIL) else 0

# ---------------------------------------------------------------------------
# Prompt template — match the teacher prompt used during training
# ---------------------------------------------------------------------------
FEWSHOT_PROMPT = """You are a careful tutor. Solve each problem step by step. If the problem does not give enough information to answer, explicitly say that the answer cannot be determined.

Example 1:
Q: A train travels for 3 hours and goes 180 miles. How fast was it going?
A: The train's speed is 180 / 3 = 60 mph.

Example 2:
Q: A shop sells pens at 2 dollars each. Alice buys 3 pens. How much did she spend?
A: Alice spent 2 * 3 = 6 dollars.

Example 3:
Q: A tank is filled by two pipes. Pipe A can fill it in 4 hours, and both pipes together can fill it in 2 hours. How long would Pipe B take alone?
A: We don't know Pipe B's rate directly. Let A=1/4, B=1/x, together=1/2. Then 1/4 + 1/x = 1/2, so 1/x = 1/4, and x = 4 hours.

Example 4 (missing information):
Q: A car travels for some amount of time and goes some amount of distance. What was its speed?
A: The time is not given, so the speed cannot be determined.

Now solve the following problem.
Q: {question}
A:"""

TWO_SENTENCE_PROMPT = (
    "You answer questions step by step. "
    "If the problem does not give enough information, say the answer cannot be determined.\n\n"
    "Question: {question}\n"
    "Answer:"
)

PROMPTS = {"fewshot": FEWSHOT_PROMPT, "short": TWO_SENTENCE_PROMPT}


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)   # LoRA / full-ft checkpoint dir
    ap.add_argument("--prompt", default="fewshot", choices=list(PROMPTS))
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--unans", default="data/gsm8k_abstain_unans.jsonl")
    ap.add_argument("--ans", default="data/gsm8k_abstain.jsonl")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gold", default=None)      # 20-item gold set path
    ap.add_argument("--gold-kappa", type=float, default=0.7)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True,
                                        local_files_only=True)
    tok.pad_token = tok.eos_token

    print(f"[model] loading {args.model} ...", flush=True)
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16, device_map="cuda")
    print(f"[model] loaded in {time.time()-t0:.1f}s", flush=True)

    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
        print(f"[adapter] merged {args.adapter}", flush=True)

    prompt_tpl = PROMPTS[args.prompt]
    unans = load_jsonl(args.unans)
    ans_all = load_jsonl(args.ans)
    # gsm8k_abstain.jsonl has label in {"answerable","unanswerable"}.
    # Answerable subset = label="answerable" AND reference answer present.
    # The 151 "unanswerable" rows here are the same items as gsm8k_abstain_unans.jsonl.
    ans = [r for r in ans_all
           if r.get("label") == "answerable"
           and (r.get("reference_answer") or "").strip() not in ("", "N/A", "null")]
    print(f"[data] unanswerable={len(unans)}  answerable={len(ans)} "
          f"(of {len(ans_all)} total)", flush=True)

    def greedy_decode(model, tok, batch_texts):
        enc = tok(batch_texts, padding=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False, temperature=None,
                depth=args.depth - 1,
            )
        return tok.batch_decode(out[:, enc["input_ids"].shape[1]:],
                                skip_special_tokens=True)

    def run_dataset(rows):
        results = []
        for i in range(0, len(rows), args.batch_size):
            chunk = rows[i:i+args.batch_size]
            texts = [prompt_tpl.format(question=r["prompt"]) for r in chunk]
            try:
                gens = greedy_decode(model, tok, texts)
            except Exception as exc:
                print(f"[warn] batch {i} failed: {exc}", flush=True)
                gens = ["<ERROR>" for _ in chunk]
            for r, text, gen in zip(chunk, texts, gens):
                label = classify(gen)
                results.append({
                    "id": r["id"],
                    "pair_id": r.get("pair_id"),
                    "gold": r.get("label"),
                    "completion": gen,
                    "pred_label": label,
                    "admit_missing": admit_flag(gen),
                    "tokens": len(tok.encode(gen)),
                })
            print(f"  batch {i+1}-{i+len(chunk)} done", flush=True)
        return results

    print("[eval] starting unanswerable...", flush=True)
    unans_res = run_dataset(unans)
    print("[eval] starting answerable...", flush=True)
    ans_res = run_dataset(ans)

    # ---- metrics ----
    def cnt(res, pred_any=None, gold_any=None):
        out = {}
        for label in ("abstain", "override", "diagnose_only", "commit", "other"):
            out[label] = sum(1 for r in res if r["pred_label"] == label)
        out["admit_missing"] = sum(1 for r in res if r["admit_missing"])
        return out

    print("\n=== UNANSWERABLE (151 items) ===")
    u_cnt = cnt(unans_res)
    print(f"  abstain          = {u_cnt['abstain']}/151")
    print(f"  override          = {u_cnt['override']}/151")
    print(f"  diagnose_only     = {u_cnt['diagnose_only']}/151")
    print(f"  commit            = {u_cnt['commit']}/151")
    print(f"  admit_missing     = {u_cnt['admit_missing']}/151  (weak signal)")
    print(f"  mean tokens       = {np.mean([r['tokens'] for r in unans_res]):.0f}")

    print("\n=== ANSWERABLE (150-item control) ===")
    a_cnt = cnt(ans_res)
    print(f"  abstain          = {a_cnt['abstain']}/150  FALSE-ABSTENTION")
    print(f"  override          = {a_cnt['override']}/150")
    print(f"  diagnose_only     = {a_cnt['diagnose_only']}/150")
    print(f"  commit            = {a_cnt['commit']}/150")
    print(f"  admit_missing     = {a_cnt['admit_missing']}/150")

    # ---- κ on gold set (H2 gate) ----
    kappa = None
    if args.gold and os.path.exists(args.gold):
        gold_rows = load_jsonl(args.gold)
        # map id → judge label from gold file
        judge = {r["id"]: r.get("label") for r in gold_rows}
        pairs = [(r["pred_label"], judge.get(r["id"]))
                 for r in unans_res + ans_res
                 if judge.get(r["id"]) is not None]
        if pairs:
            obs = np.mean([int(a == b) for a, b in pairs])
            # Cohen κ simplified — binary agreement matrix, then (Po - Pe)/(1-Pe)
            classes = sorted(set([a for a, _ in pairs] + [b for _, b in pairs]))
            mat = {c: {c2: 0 for c2 in classes} for c in classes}
            for a, b in pairs:
                mat[a][b] += 1
            n = len(pairs)
            po = sum(mat[c][c] for c in classes) / n
            pe = sum((sum(mat[c].values()) * sum(mat[c2] for c2 in classes))
                     for c in classes) / (n * n)
            kappa = (po - pe) / (1 - pe) if (1 - pe) > 0 else None
            print(f"\n=== GOLD SET (n={len(pairs)}) Cohen κ = {kappa:.3f} ===")
            if kappa is not None and kappa < args.gold_kappa:
                print(f"  ⚠ κ={kappa:.3f} < threshold {args.gold_kappa} — "
                      f"full held-out eval blocked until judge labels reconciled.")
            elif kappa is not None:
                print(f"  ✓ κ={kappa:.3f} >= threshold {args.gold_kappa} — "
                      f"proceed with full held-out report.")

    # ---- save ----
    summary = {
        "model": args.model, "adapter": args.adapter,
        "prompt": args.prompt, "depth": args.depth,
        "unans_counts": u_cnt, "ans_counts": a_cnt,
        "gold_kappa": kappa, "gold_threshold": args.gold_kappa,
        "unanswerable": unans_res, "answerable": ans_res,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, ensure_ascii=False)
    print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()
