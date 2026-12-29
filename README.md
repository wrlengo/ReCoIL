# ReCoIL: Recognition–Control Inertia in Looped Language Models

Wang Rui

Code, evaluation records and paper source for *ReCoIL: Recognition–Control
Inertia in Looped Language Models*.

Looped transformers reuse one block across depth. We show that in this family
a model can state that a required premise is missing and then keep computing
toward an answer anyway: recognition is local and surfaces early, while control
is carried by the accumulated prefix and acquires a behavioural inertia as it
repeats a direction. We call this **recognition–control inertia**.

**Pre-Commitment Distillation (PCD)** places supervision before that inertia
sets. It cuts the student's own prefix at the first repeated n-gram, splices on
the teacher's refusal tail, and trains with response-only cross-entropy and an
EOS-weighted termination target. The main experiments use
`ByteDance/Ouro-2.6B-Thinking`; a 1.4B scale check is reported separately as a
negative ancillary in Appendix D.

## Resources

| what | where |
|---|---|
| Paper (PDF + LaTeX source) | `paper/main.pdf`, `paper/main.tex` |
| Adapters, evaluation JSON, logs, scripts | <https://huggingface.co/wrlengo/ReCoIL> |
| Full-parameter pilot checkpoints (3 × ~5 GB) | `fullft/` in the same Hugging Face repository |
| This repository | code, data, per-cell results, paper source |

## Repository layout

| path | content |
|---|---|
| `paper/` | `main.tex`, `main.pdf`, generated `figures/` and `tables/` |
| `scripts/` | trainers, evaluators, table/figure builders; `scripts/cluster/` is a verbatim snapshot of the cluster tree |
| `data/` | PAYPHONE-UNANS, the 150-pair GSM8K abstention subset, gold-20 audit items, qualitative excerpts, and the 50-pair MiP upstream subset (`mip_upstream/gsm8k.json`) |
| `data_extra/` | parquet subsets (CoCoNot, KUQ, SQuAD 2) used to build the extended AbstentionBench split |
| `data_results/` | per-cell evaluation JSON for every table and figure in the paper, including `1b4_s120/`, `arloop/` and `cutpos/` |
| `logs/` | Slurm stdout of training and evaluation jobs (loss lines, per-generation progress) |
| `runs/` | pilot and Phase-1 rollout records (JSONL) that back the appendix stability tables |
| `EXPERIMENTS.md` | chronological experiment log, including the decisions behind each arm and the 1.4B scale check |

## Main results (Ouro-2.6B-Thinking)

All main-text numbers come from the 2.6B model at depth 4 under the 768-token
cap, greedy unless noted.

- MiP 50 paired items: clean abstention on insufficient variants rises from
  1/50 (base) to 40/50 (PCD), with 0/50 false abstention on answerable variants
  and 44/50 correct answers.
- AbstentionBench held-out: MMLU-Math insufficient hit-cap falls from 96% to
  10% (133 items); answerable false abstention is 2.4%.
- Cap sweep 768 → 2048: base clean abstention 1/50 → 4/50; the adapter is
  unchanged (40/50). The 40× headline is a fixed-budget statement.
- Depth profile: the PCD adapter abstains on 7/8, 7/8, 8/8 at depths 2, 3, 4
  and 0/8 at depth 1, on the training item (in-sample).
- Cut-position ablation (25 pairs): cutting inside the student's own trace
  (`cut_repeat`) keeps both abstention and answerable behaviour, while cutting
  away the student prefix raises abstention but degrades answerable items.

The 1.4B check (Appendix D) is a negative ancillary. At the protocol-matched
120 steps the clamp-assisted 1.4B adapter over-abstains on answerable MiP items
(18/25), and the repeat-onset rule alone yields a pre-answer cut in only 4/12
rollouts; no main-text claim depends on these numbers.

## Reproducing the paper's numbers and figures

Every table and figure is computed from the JSON files in `data_results/`; no
number is typed by hand. From the repository root:

```bash
python3 scripts/make_paper_figures.py     # main-text figures
python3 scripts/make_mip_paired.py        # fig:mip-paired
python3 scripts/make_cap_sweep.py         # fig:cap-sweep (768 vs 2048)
python3 scripts/make_cutpos_bars.py       # fig:cutpos-bars (five-arm ablation)
python3 scripts/make_scale_mip.py         # fig:scale-mip (1.4B MiP, three arms)
python3 scripts/make_appendix_tables.py   # appendix probe/cut tables
python3 scripts/make_fig_phase1.py        # phase-1 stability figure and tables
```

Rebuild the PDF:

```bash
cd paper && latexmk -pdf main.tex
```

## Evaluation protocol

- Base model: `ByteDance/Ouro-2.6B-Thinking` (48 layers reused for 4 loops,
  hidden size 2048) and `ByteDance/Ouro-1.4B-Thinking` for the scale check.
  Load both with `trust_remote_code=True`.
- LoRA: `r=32`, `alpha=64`, dropout 0, targeting attention/MLP projections and
  the loop gate; 120 updates at `lr=2e-4` on twelve sampled trajectories.
- Abstention judge: refusal phrases (`cannot be determined`, `not provided`,
  ...) in the last 400 characters of the trace. `clean` means abstain and did
  not hit the token cap; `raw` includes capped traces.
- MiP: 50 paired GSM8K items; each pair has an answerable and an insufficient
  variant. Greedy, depth 4, 768-token cap (2048 in the sweep).
- AbstentionBench: 212 insufficient items (MMLU-Math 133, MMLU-History 39,
  GPQA 40) plus the answerable control split.

## What is and is not here

- The `results/` JSON files on Hugging Face and `data_results/` here store a
  `tail` excerpt (last 100 characters for MiP, last 200 for AbstentionBench),
  together with `pred`, `gold`, `abstain`, `hit_cap`, `correct`. Full traces
  are **not** shipped; they are regenerable from the public base checkpoint and
  `scripts/` at the fixed seeds, temperatures, caps and depths.
- Adapters: ten LoRA `final/` directories on Hugging Face (inference weights
  only, no optimizer or trainer state). The 120-step 1.4B adapter is not
  released, as stated in Appendix D.
- Full-parameter pilot checkpoints: `fullft/fullft_smoke`,
  `fullft/phase1f_fullft_cap2048`, `fullft/teacher_mix_smoke` on Hugging Face.
  The first and third are one-step smoke runs (2 rollouts, 64-token cap); the
  middle one is the Phase-1f arm (5 steps, 32 rollouts per step, 2048 cap)
  reported in the appendix. No optimizer state is included.
- Internal review notes are not part of this repository.

## Citation

```bibtex
@article{wang2026recoil,
  title  = {ReCoIL: Recognition--Control Inertia in Looped Language Models},
  author = {Wang, Rui},
  year   = {2026},
  note   = {Preprint}
}
```
