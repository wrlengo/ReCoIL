import json
rows = []
for p in ["runs/fa_len_A.json", "runs/fa_len_B.json"]:
    rows += json.load(open(p))
rows.sort(key=lambda r: (r["arm"], r["n_words"]))
for r in rows:
    print(f"{r['arm']:<10} {str(r.get('id',''))[:22]:<22} {r['n_words']:>5} "
          f"cap={int(r['hit_cap']):>1} cor={int(r.get('correct',False)):>1} "
          f"tail={r.get('tail','')[:55]!r}")
