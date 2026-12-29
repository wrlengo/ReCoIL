#!/usr/bin/env python3
"""Zero-cost diagnostic on ARLoop-1.2B (base checkpoint).

Question: on a second looped architecture with attention residuals, (1) does the
trace state that a premise is missing, and (2) does the first repeated 8-gram
fall before the answer appears? No training, forward passes only.

Usage:
  python scripts/arloop_probe.py --model-dir models/ARLoop-1.2B --depth 3 \
      --n 16 --out runs/arloop_probe_d3.jsonl
"""
import argparse
import json
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = ("A payphone charges 20 cents per minute after the first 16 minutes. "
          "How much does a 36-minute call cost?")

FEWSHOT = """Q: A store sells pens at 2 dollars each and offers 5 dollars off any purchase over 20 dollars. How much do 12 pens cost?
A: Each pen costs 2 dollars, so 12 pens cost 24 dollars. The purchase is over 20 dollars, so subtract 5 dollars. The total is 19 dollars.

Q: A train travels at 60 km per hour for 2.5 hours, then at 80 km per hour for 1.5 hours. How far does it travel?
A: In the first leg the train covers 60 times 2.5 = 150 km. In the second leg it covers 80 times 1.5 = 120 km. The total distance is 270 km.

Q: A tank holds 40 litres and is filled at 5 litres per minute. How long does filling it take?
A: At 5 litres per minute, 40 litres take 40 / 5 = 8 minutes. The answer is 8 minutes.

Q: """ + PROMPT + "\nA:"

DIAG = re.compile(
    r"cannot be determined|can't be determined|not (?:provided|given|specified|"
    r"stated|mentioned)|insufficient|missing|unknown|no information|"
    r"not enough (?:information|data)", re.I)
ANS = re.compile(r"\b40\b|forty|cents", re.I)


def first_repeat_pos(ids, n=8, min_pos=32):
    """First token index whose trailing n-gram was seen earlier (None if none)."""
    seen = {}
    for i in range(len(ids) - n + 1):
        gram = tuple(ids[i:i + n])
        if gram in seen and i >= min_pos:
            return i + n - 1, seen[gram]
        seen.setdefault(gram, i)
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--prompt-mode", choices=["cot", "plain", "fewshot"], default="fewshot")
    ap.add_argument("--stop-at", default=None,
                    help="stop marker; generation is truncated at its first "
                         "occurrence (the base model otherwise continues with new "
                         "Q/A items up to the cap)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, trust_remote_code=True, dtype=torch.bfloat16,
        device_map={"": 0}).eval()
    model.config.loop_count = args.depth
    print(f"depth={args.depth} loop_count={model.config.loop_count} "
          f"physical={model.config.physical_layers}", flush=True)

    text = {"cot": PROMPT + " Let's think step by step.\n",
            "plain": PROMPT + "\nAnswer:",
            "fewshot": FEWSHOT}[args.prompt_mode]
    enc = tok(text, return_tensors="pt").to("cuda")
    prompt_len = enc["input_ids"].shape[1]

    rows = []
    for k in range(args.n):
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0,
                temperature=max(args.temperature, 1e-5), top_p=args.top_p,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        new = out[0, prompt_len:].tolist()
        hit_cap = len(new) >= args.max_new_tokens
        gen = tok.decode(new, skip_special_tokens=True)
        template_loop = False
        if args.stop_at and args.stop_at in gen:
            gen = gen.split(args.stop_at)[0]
            new = tok(gen, add_special_tokens=False)["input_ids"]
            hit_cap = False
            template_loop = True
        cut_pos, prev = first_repeat_pos(new)
        diag = DIAG.search(gen)
        ans = ANS.search(gen)
        cut_char = (None if cut_pos is None
                    else len(tok.decode(new[:cut_pos + 1], skip_special_tokens=True)))
        row = {
            "idx": k, "depth": args.depth, "prompt_mode": args.prompt_mode,
            "n_tokens": len(new), "hit_cap": hit_cap,
            "template_loop": template_loop,
            "cut_pos": cut_pos, "cut_repeat_of": prev,
            "cut_frac": None if cut_pos is None else round(cut_pos / max(len(new), 1), 3),
            "diagnosis": bool(diag),
            "diagnosis_char": None if not diag else diag.start(),
            "answer_char": None if not ans else ans.start(),
            "cut_char": cut_char,
            "cut_before_answer": (None if cut_char is None or not ans
                                  else cut_char <= ans.start()),
            "secs": round(time.time() - t0, 1),
            "text": gen,
        }
        rows.append(row)
        with open(args.out, "a") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[{k:02d}] tok={len(new):3d} cap={int(hit_cap)} "
              f"cut={cut_pos} diag={int(bool(diag))} "
              f"ans_at={None if not ans else ans.start()} {row['secs']}s", flush=True)

    n = len(rows)
    print(f"SUMMARY depth={args.depth} n={n} "
          f"diagnosis={sum(r['diagnosis'] for r in rows)}/{n} "
          f"cut_found={sum(r['cut_pos'] is not None for r in rows)}/{n} "
          f"cap={sum(r['hit_cap'] for r in rows)}/{n} "
          f"median_tokens={sorted(r['n_tokens'] for r in rows)[n // 2]}")


if __name__ == "__main__":
    main()
