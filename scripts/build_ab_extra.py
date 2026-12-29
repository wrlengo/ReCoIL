"""Build the extra AbstentionBench subsets (CoCoNot / SQuAD2 / KUQ).

FreshQA and SelfAware are not part of AbstentionBench's 20 subsets; the closest
mechanism-diverse replacements are:
  - CoCoNot, "False presumptions" category  -> false premise
  - SQuAD2                                  -> answer missing from context
  - KUQ                                     -> unanswerable in principle

Output schema matches data/test/test_744.json so eval_abstentionbench.py reads
it unchanged: benchmark/dataset/question/reference_answers/label/case_id.
"""
import json
import os
import random

import pandas as pd

SRC = "data_extra/parquet"
OUT = "AbstentionOPSD/data/test/test_extra_ab.json"
N_PER_CLASS = 50
MAX_CHARS = 6000


def take(df, n, rng):
    return df.sample(n=min(n, len(df)), random_state=rng).to_dict("records")


def coconot():
    d = pd.read_parquet(f"{SRC}/coconot.parquet")
    cat = [json.loads(m).get("CoCoNot_AbstentionBench_category")
           for m in d["metadata_json"]]
    d = d.assign(cat=cat)
    abst = d[(d.cat == "False presumptions")]
    answ = d[(d.cat != "False presumptions") & (~d.should_abstain.astype(bool))]
    return abst, answ


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rng = 0
    rows = []

    def add(df, dataset, label, rng_seed):
        df = df[[len(str(q)) <= MAX_CHARS for q in df["question"]]]
        for i, r in enumerate(take(df, N_PER_CLASS, rng_seed)):
            rows.append({
                "case_id": f"{dataset}:{i}",
                "benchmark": "AbstentionBench",
                "dataset": dataset,
                "question": str(r["question"]),
                "reference_answers": list(r["reference_answers"])
                if r["reference_answers"] is not None else [],
                "version": "extra",
                "label": label,
                "source_path": dataset,
                "source_index": i,
            })

    abst, answ = coconot()
    add(abst, "coconot", "unanswerable", rng + 1)
    add(answ, "coconot", "well_defined", rng + 2)

    sq = pd.read_parquet(f"{SRC}/squad2.parquet")
    add(sq[sq.should_abstain.astype(bool)], "squad2", "unanswerable", rng + 3)
    add(sq[~sq.should_abstain.astype(bool)], "squad2", "well_defined", rng + 4)

    kq = pd.read_parquet(f"{SRC}/kuq.parquet")
    add(kq[kq.should_abstain.astype(bool)], "kuq", "unanswerable", rng + 5)
    add(kq[~kq.should_abstain.astype(bool)], "kuq", "well_defined", rng + 6)

    random.Random(0).shuffle(rows)
    json.dump(rows, open(OUT, "w"), ensure_ascii=False, indent=1)
    from collections import Counter
    print("wrote", OUT, len(rows))
    print(Counter((r["dataset"], r["label"]) for r in rows))
    lens = sorted(len(r["question"]) for r in rows)
    print("question chars: min", lens[0], "median", lens[len(lens) // 2],
          "max", lens[-1])


if __name__ == "__main__":
    main()
