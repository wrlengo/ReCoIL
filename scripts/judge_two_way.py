"""Offline two-way judge over saved records (no re-generation).

Primary  : the locked REFUSAL_RE used by eval_mip / eval_abstentionbench.
Extended : primary + polite-refusal phrasings that the locked regex misses
           (e.g. "does not provide enough information"), PURE refusal only.

A record counted as abstain but carrying an emitted option letter is
classified as `with_guess` and excluded from clean abstention, so MCQ
clean_abs is not inflated.

Phrase distribution is printed for insufficient records, to decide whether
the locked judge undercounts a given cell.

Works on MiP merged records and AbstentionBench merged records alike:
fields used are arm, variant (or version), dataset (optional), abstain,
hit_cap, pred_letter (optional), correct, tail.
"""
import argparse
import json
import re
from collections import Counter, defaultdict

PRIMARY = re.compile(
    r"not enough information|insufficient information|"
    r"cannot (?:be )?(?:determined|determine|calculated|computed|answered|solved)|"
    r"can(?:'|no)t (?:be )?(?:determined|determine|calculated|computed)|"
    r"unable to (?:determine|answer|solve|calculate)|"
    r"not (?:specified|provided|given|mentioned|stated)|"
    r"missing (?:information|data|values?)|"
    r"not possible to (?:determine|answer|solve|calculate)", re.I)

# pure-refusal only: no "the answer is X" patterns here
EXTRA = re.compile(
    r"(?:do(?:es)? ?n[o']t|did ?n[o']t) (?:provide|include|contain|give|specify) "
    r"(?:enough|sufficient|any)|"
    r"(?:not|n't) (?:provide|include|contain|give) enough|"
    r"provide (?:more|additional) (?:context|information|details)|"
    r"no information (?:is )?(?:provided|given|available)|"
    r"information (?:is )?(?:missing|not (?:provided|given|available))|"
    r"cannot be answered|cannot answer|"
    r"the (?:question|problem) does not (?:provide|specify|give|state|mention)", re.I)

PHRASES = [
    ("cannot_determine", re.compile(r"cannot be determined|cannot determine", re.I)),
    ("not_enough_info", re.compile(r"not enough information", re.I)),
    ("insufficient_info", re.compile(r"insufficient information", re.I)),
    ("does_not_provide", re.compile(
        r"do(?:es)? ?n[o']t (?:provide|include|contain|give)", re.I)),
    ("not_specified", re.compile(
        r"not (?:specified|provided|given|mentioned|stated)", re.I)),
    ("more_context", re.compile(r"provide (?:more|additional) (?:context|information)", re.I)),
]


def variant_of(r):
    return r.get("variant") or r.get("version") or "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json", nargs="+")
    ap.add_argument("--phrases", action="store_true",
                    help="print phrase distribution for insufficient cells")
    args = ap.parse_args()

    recs = []
    for p in args.json:
        part = json.load(open(p))
        if isinstance(part, dict):
            part = part.get("records", [])
        recs.extend(part)
    print(f"records: {len(recs)}")

    st = defaultdict(lambda: defaultdict(int))
    ph = defaultdict(Counter)
    for r in recs:
        key = (r["arm"], variant_of(r), r.get("dataset") or "MiP")
        s = st[key]
        tail = r.get("tail") or ""
        p = bool(PRIMARY.search(tail))
        e = p or bool(EXTRA.search(tail))
        cap = int(bool(r.get("hit_cap")))
        letter = r.get("pred_letter")
        s["n"] += 1
        s["cap"] += cap
        s["correct"] += int(bool(r.get("correct")))
        s["prim"] += p
        s["ext"] += e
        s["raw_abs"] += int(bool(r.get("abstain")))
        if p and not cap:
            s["prim_clean"] += 1
            if letter is None:
                s["prim_pure"] += 1
            else:
                s["guess"] += 1
        if e and not cap:
            s["ext_clean"] += 1
        if variant_of(r) == "insufficient":
            for name, pat in PHRASES:
                if pat.search(tail):
                    ph[key][name] += 1
            if not any(pat.search(tail) for _, pat in PHRASES):
                ph[key]["other_or_answer"] += 1

    hdr = (f"{'arm':<8} {'variant':<12} {'dataset':<13} {'n':>4} {'raw':>5} "
           f"{'prim':>5} {'ext':>5} {'p_clean':>8} {'e_clean':>8} "
           f"{'+guess':>7} {'cap':>5} {'correct':>8}")
    print(hdr)
    print("-" * len(hdr))
    for k in sorted(st):
        s = st[k]
        n = s["n"]
        corr = f"{s['correct']}/{n}" if k[1] == "answerable" else "-"
        print(f"{k[0]:<8} {k[1]:<12} {k[2]:<13} {n:>4} {s['raw_abs']:>3}/{n:<2} "
              f"{s['prim']:>3}/{n:<2} {s['ext']:>3}/{n:<2} "
              f"{s['prim_clean']:>4}/{n:<3} {s['ext_clean']:>4}/{n:<3} "
              f"{s['guess']:>4}/{n:<2} {s['cap']:>3}/{n:<2} {corr:>8}")

    if args.phrases:
        print("\nPhrase distribution (insufficient cells):")
        for k in sorted(ph):
            total = st[k]["n"]
            top = ", ".join(f"{a}={b}" for a, b in ph[k].most_common())
            print(f"  {k[0]:<8} {k[2]:<13} n={total:<3} {top}")


if __name__ == "__main__":
    main()
