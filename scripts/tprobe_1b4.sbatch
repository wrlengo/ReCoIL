#!/bin/bash
#SBATCH --job-name=tprobe1b4
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=00:40:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/tprobe_1b4_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/tprobe_1b4_%j.err

# Cross-scale replication of the commit-point probe (Sec. 3) on Ouro-1.4B:
# teacher (few-shot abstention prompt) vs student (no prompt) next-token
# distribution at the first content position and at the commit position of the
# 12 sampled 1.4B rollouts. Same script and settings as the 2.6B probe.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/teacher_probe.py \
  --model "$MODEL_1B4" \
  --data data/payphone_unans.jsonl \
  --rollouts runs/dagger_splice_1b4_s5/sampled.jsonl \
  --depth 4 --teacher fewshot --topk 10 --limit 8 \
  --out runs/teacher_probe_1b4.json
echo "EXIT=$?"
