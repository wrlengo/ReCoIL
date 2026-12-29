#!/bin/bash
#SBATCH --job-name=traj_probe
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=00:30:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_traj_probe_%j.out

# Zero-cost check: student next-token mass on refusal tokens at the teacher's
# own refusal positions.
set -e
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/teacher_traj_probe.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --teacher_text data/qualitative/payphone_fewshot_d4_abstain.txt \
  --depth 4 --teacher fewshot --topk 10 \
  --out runs/teacher_traj_probe.jsonl
