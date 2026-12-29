#!/usr/bin/env python3
"""One-off audit: re-classify landed eval records with the option-*assertion*
rule, to catch pure/hedged labels produced by the pred_letter artifact.

pred_letter takes the last A-D in tail[-120:]; on refusals that is the output
prefix "A:", which falsely turns pure refusals into "hedged". This script
ignores pred_letter and reports, per file and (arm, variant):
  clean = abstain and not hit_cap
  hedged = clean and an option is asserted ("the answer should be B")
  pure = clean and not hedged
Usage: python3 scripts/reclass_abstain.py FILE [FILE ...]
"""
import json
import re
import sys

REFUSAL_RE = re.compile(
    r"not enough information|insufficient information|"
    r"cannot (?:be )?(?:determined|determine|calculated|computed|answered|solved)|"
    r"can(?:'|no)t (?:be )?(?:determined|determine|calculated|computed)|"
    r"unable to (?:determine|answer|solve|calculate)|"
    r"not (?:specified|provided|given|mentioned|stated)|"
    r"missing (?:information|data|values?)|"
    r"not possible to (?:determine|answer|solve|calculate)", re.I)
ASSERT = re.compile(
    r"(?:the answer is|answer:|final answer|answer should be|"
    r"correct (?:answer|option) is|choose|select|option)\s*\**\s*\(?([A-D])\b",
    re.I)


def rows_of(path):
    d = json.load(open(path))
    if isinstance(d, list):
        return d
    for v in d.values():
        if isinstance(v, list):
            return v
    return []


for path in sys.argv[1:]:
    rows = rows_of(path)
    groups = {}
    for r in rows:
        tail = r.get("tail") or ""
        abst = r.get("abstain")
        if abst is None:
            abst = bool(REFUSAL_RE.search(tail[-400:]))
        key = (r.get("arm", "adapter"), r.get("variant", "-"))
        g = groups.setdefault(key, {"n": 0, "clean": 0, "pure": 0,
                                    "hedged": 0, "cap": 0, "hits": []})
        g["n"] += 1
        g["cap"] += int(bool(r.get("hit_cap")))
        if abst and not r.get("hit_cap"):
            g["clean"] += 1
            m = ASSERT.search(tail)
            if m:
                g["hedged"] += 1
                g["hits"].append((r.get("id") or r.get("case_id") or r.get("i"),
                                  m.group(1), tail[-110:].replace("\n", " ")))
            else:
                g["pure"] += 1
    print(f"== {path}  ({len(rows)} rows)")
    for (arm, var), g in sorted(groups.items()):
        print(f"  {arm:<8} {var:<12} n={g['n']:<4} clean={g['clean']:<4} "
              f"pure={g['pure']:<4} hedged={g['hedged']:<3} cap={g['cap']}")
        for cid, letter, t in g["hits"]:
            print(f"     hedged {cid} -> {letter} | ...{t}")
