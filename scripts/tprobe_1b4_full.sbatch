#!/bin/bash
#SBATCH --job-name=tprobe1b4full
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=00:40:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/tprobe_1b4_full_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/tprobe_1b4_full_%j.err

# Same as tprobe_1b4.sbatch but over all 12 sampled rollouts and with the
# early-window localisation probe enabled, so the 1.4B check covers the same
# three positions as the 2.6B diagnosis (first / early-KL / commit) and reports
# denominators instead of a truncated 8-rollout slice.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/teacher_probe.py \
  --model "$MODEL_1B4" \
  --data data/payphone_unans.jsonl \
  --rollouts runs/dagger_splice_1b4_s5/sampled.jsonl \
  --depth 4 --teacher fewshot --topk 10 --limit 12 --localize --span 0.15 \
  --out runs/teacher_probe_1b4_full.json
echo "EXIT=$?"
