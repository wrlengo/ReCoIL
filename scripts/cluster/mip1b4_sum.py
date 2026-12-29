import glob
import json
from collections import defaultdict

rows = []
for p in sorted(glob.glob("runs/eval_mip_1b4_s*.json")):
    rows += json.load(open(p))
print("raw records:", len(rows))
keys = [(r["arm"], r["variant"], r["i"]) for r in rows]
uniq = {}
for k, r in zip(keys, rows):
    uniq[k] = r
print("unique keys:", len(uniq), "duplicates dropped:", len(rows) - len(uniq))
idx = sorted({r["i"] for r in uniq.values()})
print("item index range:", idx[0], "-", idx[-1], "count:", len(idx))
g = defaultdict(lambda: [0, 0, 0, 0, 0])
for r in uniq.values():
    s = g[(r["arm"], r["variant"])]
    s[0] += 1
    s[1] += int(r["abstain"])
    s[2] += int(r["abstain"] and not r["hit_cap"])
    s[3] += int(r["hit_cap"])
    if not r["hit_cap"]:
        s[4] += int(bool(r.get("correct")))
for k, v in sorted(g.items()):
    print(k, "n", v[0], "abstain", v[1], "clean", v[2], "cap", v[3],
          "corr_nc", v[4])
