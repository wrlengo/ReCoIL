#!/bin/bash
#SBATCH --job-name=trunc_probe
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=01:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_trunc_probe_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_trunc_probe_%j.err

# B probe: cut the student prefix just before the answer-commitment token and
# ask the few-shot teacher whether it abstains. Positive -> abstention basin is
# reachable and only the syntactic commitment pushes it out; negative -> the
# teacher continues the answer even without the commitment token.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/teacher_truncation_probe.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --rollouts runs/teacher_a1p0_fwd10/rollouts_step10.jsonl \
  --depth 4 --teacher fewshot --topk 12 --gen_tokens 48 --drops 1,2 \
  --out runs/teacher_truncation_probe_step10.jsonl
echo "EXIT=$?"
