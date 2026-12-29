#!/bin/bash
#SBATCH --job-name=teacher_probe
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=01:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_probe_%j.out

# Prefix-misalignment diagnostic: teacher top-k at the student's first
# completion token and at the token that opens \boxed{...}.
set -e
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/teacher_probe.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --rollouts runs/phase1f_fullft_cap2048/rollouts_step2.jsonl \
  --depth 4 --teacher fewshot --topk 10 --limit 8 --localize \
  --out runs/teacher_probe_step2.jsonl
