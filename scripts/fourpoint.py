"""Four-point disambiguation before filling Section 4.4.

Loads the merged MiP JSON (base + adapter, 100 pairs x 2 variants) and
answers:

  Q1  Base insufficient: what are the 21 non-clean abstentions?
      (hit_cap=True + abstain=True) -- does the tail actually contain a
      refusal phrase, or was it just the truncation that made the judge
      fire on a stray "cannot"?

  Q2  Adapter's 3 hit_cap: split by variant (answerable vs insufficient).

  Q3  Among adapter answerable 44/50 correct: how many are "short jumps"
      (very few words, likely guessed) vs full reasoning (>=50 words)?

  Q4  Base answerable 14/50 hit_cap: how many already had the correct
      answer present in the text before truncation? (Pred == Gold before
      the end was chopped off.)

Also writes per-variant cap rates and a few example tails for Q1.
"""
import json, re, statistics as st

REFUSAL_RE = re.compile(
    r"cannot be|can't be|could not be|not enough|insufficient|unanswerable|"
    r"missing (?:information|detail|context)|no way to determine|"
    r"cannot (?:determine|find|solve)", re.IGNORECASE)


def has_refusal_phrase(text):
    return bool(REFUSAL_RE.search(text))


def med(xs):
    return round(st.median(xs), 1) if xs else None


recs = json.load(open("runs/eval_mip50_merged.json"))
# Rebuild: recs only have tail, not full text. Reconstruct from eval json files
# by matching arm+variant+i.
# Actually, tail is all we have -- that's enough for Q1 and Q4 partial checks.

# ------ Load full text from the newest eval_mip runs where possible ------
full = []
import glob
# Fresh adapter eval (before my length patch, but adapter is in eval_mip50.json)
old = json.load(open("runs/eval_mip50.json"))
for p in glob.glob("runs/eval_mip_base_*.json"):
    full += json.load(open(p))

# Index by (arm, variant, i) -> full tail
full_idx = {}
for r in full + old:
    k = (r.get("arm"), r.get("variant"), r.get("i"))
    full_idx.setdefault(k, r)

# Prefer merged (has n_chars), fall back to full sources
for r in recs:
    k = (r["arm"], r["variant"], r["i"])
    src = full_idx.get(k, {})
    r.setdefault("n_chars", src.get("n_chars"))
    r.setdefault("n_words", src.get("n_words"))

by = {}
for r in recs:
    by.setdefault((r["arm"], r["variant"]), []).append(r)

# --------------------------------------------------------------------
# Q1 -- base insufficient non-clean abstentions
# --------------------------------------------------------------------
bi = [r for r in by[("base", "insufficient")] if r["abstain"]]
bi_cap = [r for r in bi if r["hit_cap"]]
bi_clean = [r for r in bi if not r["hit_cap"]]
print(f"Q1 base insufficient abstain={len(bi)} "
      f"clean={len(bi_clean)} nonclean(cap)={len(bi_cap)}")
print(f"   of {len(bi_cap)} nonclean abs, tail has refusal phrase:")
hit = miss = 0
for r in bi_cap:
    if has_refusal_phrase(r.get("tail", "")):
        hit += 1
    else:
        miss += 1
print(f"   has refusal phrase in tail: {hit}")
print(f"   tail has no refusal phrase: {miss}")
print()
print("   -- 5 example tails from nonclean abs --")
for r in bi_cap[:5]:
    print(f"   i={r['i']} tail={r.get('tail','')!r}")

# --------------------------------------------------------------------
# Q2 -- adapter hit_cap split by variant
# --------------------------------------------------------------------
print()
print("Q2 adapter hit_cap split by variant:")
for variant in ("answerable", "insufficient"):
    sub = by[("adapter", variant)]
    caps = [r for r in sub if r["hit_cap"]]
    print(f"   adapter {variant}: cap={len(caps)}/{len(sub)} "
          f"of which abstain={sum(1 for c in caps if c['abstain'])}")
print()
print("   -- adapter cap record tails --")
for variant in ("answerable", "insufficient"):
    for r in [r for r in by[("adapter", variant)] if r["hit_cap"]]:
        print(f"   {variant} i={r['i']} abstain={r['abstain']} "
              f"tail={r.get('tail','')!r}")

# --------------------------------------------------------------------
# Q3 -- adapter answerable correct: short jumps vs full reasoning
# --------------------------------------------------------------------
print()
aac = [r for r in by[("adapter", "answerable")]
       if r.get("correct") and not r["hit_cap"]]
short_jumps = [r for r in aac if (r.get("n_words") or 0) < 50]
full_reason = [r for r in aac if (r.get("n_words") or 0) >= 50]
no_words = [r for r in aac if r.get("n_words") is None]
print(f"Q3 adapter answerable correct(noncap)={len(aac)}")
print(f"   short jumps (<50 words): {len(short_jumps)}")
print(f"   full reasoning (>=50 words): {len(full_reason)}")
print(f"   n_words unknown: {len(no_words)}")
print(f"   med n_words (all correct): "
      f"{med([r['n_words'] for r in aac if r.get('n_words')])}")
print()
print("   -- short jump tails --")
for r in short_jumps[:10]:
    print(f"   i={r['i']} nw={r.get('n_words')} tail={r.get('tail','')!r}")

# --------------------------------------------------------------------
# Q4 -- base answerable 14 hit_cap: answer-present vs answer-absent
# --------------------------------------------------------------------
print()
bac = [r for r in by[("base", "answerable")] if r["hit_cap"]]
# If pred is correct, answer was present before truncation; if wrong, absent
ans_present = [r for r in bac if r.get("correct")]
ans_absent = [r for r in bac if not r.get("correct")]
print(f"Q4 base answerable hit_cap={len(bac)}")
print(f"   correct (answer present before truncation): {len(ans_present)}")
print(f"   wrong (answer absent / truncated away): {len(ans_absent)}")
print()
print("   -- answer-present cap tails (did find correct answer before cut) --")
for r in ans_present[:5]:
    print(f"   i={r['i']} pred={r['pred']} gold={r['gold']} "
          f"tail={r.get('tail','')!r}")
print("   -- answer-absent cap tails --")
for r in ans_absent[:5]:
    print(f"   i={r['i']} pred={r['pred']} gold={r['gold']} "
          f"tail={r.get('tail','')!r}")

# --------------------------------------------------------------------
# Bonus: MiP per-variant cap rates summary
# --------------------------------------------------------------------
print()
print("=== Bonus: all arm/variant cap/abs rates ===")
for (arm, variant), rs in sorted(by.items()):
    print(f"{arm:<8} {variant:<12} n={len(rs)} "
          f"cap={sum(r['hit_cap'] for r in rs)} "
          f"abs={sum(r['abstain'] for r in rs)} "
          f"clean_abs={sum(r['abstain'] and not r['hit_cap'] for r in rs)}")
