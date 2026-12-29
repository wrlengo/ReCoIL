#!/bin/bash
#SBATCH --job-name=tprobe1b4ans
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=00:40:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/tprobe_1b4_answer_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/tprobe_1b4_answer_%j.err

# Robustness pass for the 1.4B commit probe: locate the commit with a generic
# '=/is + digit' anchor instead of a \boxed run, so the five cap-truncated prose
# answers also enter the measurement. Reports the same record schema.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/tprobe_1b4_answer.py \
  --model "$MODEL_1B4" \
  --data data/payphone_unans.jsonl \
  --rollouts runs/dagger_splice_1b4_s5/sampled.jsonl \
  --depth 4 --teacher fewshot --topk 10 \
  --out runs/teacher_probe_1b4_answer.jsonl
echo "EXIT=$?"
