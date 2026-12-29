"""Check whether splice training prefixes already contain the answer.

Recomputes the repetition-onset cut for each sampled 1.4B rollout and flags
prefixes that already contain the committed answer or a closed think block.
"""
import json
import re

N = 8


def first_repeat_cut(ids, n=N, min_pos=128):
    seen = {}
    for i in range(min_pos, len(ids) - n + 1):
        g = tuple(ids[i:i + n])
        if g in seen:
            return i, "repeat"
        seen[g] = i
    return min(min_pos, len(ids)), "fallback"


PAT = re.compile(r"boxed|400 cents|4 dollars|4\.00")


def main(path):
    rows = [json.loads(l) for l in open(path)]
    leak = 0
    for k, r in enumerate(rows):
        ids, t = r["ids"], r["text"]
        L = len(ids)
        cut, reason = first_repeat_cut(ids, min_pos=min(128, int(0.3 * L)))
        c = int(cut / max(L, 1) * len(t))
        pre = t[:c]
        ans = bool(PAT.search(pre))
        closed = "</think>" in pre
        leak += ans or closed
        print("i=%2d L=%4d cut=%4d %-8s chars=%5d answer_in_prefix=%s "
              "think_closed_in_prefix=%s" % (k, L, cut, reason, len(t), ans, closed))
    print("leaky prefixes: %d / %d" % (leak, len(rows)))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1
         else "runs/dagger_splice_1b4_s5/sampled.jsonl")
