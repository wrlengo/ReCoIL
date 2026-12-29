#!/usr/bin/env python3
"""Compare base vs adapter on answerable items.

Decision matrix for explaining adapter's reduced hit_cap:

  noncap_length ≈ base_noncap_length & ans_pos ≈ base_ans_pos
      → explanation A (recognition transfer): same natural length, just
        cleaner termination. The gain is decisiveness, not shorter reasoning.

  noncap_length ≈ base_noncap_length & ans_pos earlier than base_ans_pos
      → explanation A variant: answer appears earlier and ends. Decisive,
        not stylistically shorter.

  noncap_length systematically shorter than base_noncap_length
      → explanation B: overall shorter-reasoning style transfer.

Fields per record:
  ans_pos (char offset of last correct numeric match) - None if no answer
  n_chars, n_words, hit_cap
"""
import glob
import json
import statistics as st


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 1) if xs else None


rows = []
for pat in ["runs/fa_len_A.json", "runs/fa_len_B.json"]:
    for p in glob.glob(pat):
        rows += json.load(open(p))

print(f"total records: {len(rows)}\n")

hdr = (f"{'arm':<8} {'n':>3} {'cap':>6} {'med_w(all)':>11} "
       f"{'med_w(noncap)':>14} {'med_correct_pos':>16} "
       f"{'pos_frac_correct':>17} {'med_nchars':>11}")
print(hdr)
print("-" * len(hdr))

for arm in ("base", "adapter"):
    rs = [r for r in rows if r["arm"] == arm]
    if not rs:
        continue
    cap = [r for r in rs if r["hit_cap"]]
    non = [r for r in rs if not r["hit_cap"]]
    cor = [r for r in rs if r.get("correct") and not r["hit_cap"]]

    def frac_pos(r):
        ap = r.get("ans_pos")
        if ap is None or not r.get("correct"):
            return None
        return ap / max(1, r["n_chars"])

    print(f"{arm:<8} {len(rs):>3} {len(cap):>3}/{len(rs):<2} "
          f"{str(med([r['n_words'] for r in rs])):>11} "
          f"{str(med([r['n_words'] for r in non])):>14} "
          f"{str(med([r['ans_pos'] for r in cor])):>16} "
          f"{str(med([frac_pos(r) for r in cor])):>17} "
          f"{str(med([r['n_chars'] for r in rs])):>11}")
