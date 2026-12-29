#!/bin/bash
#SBATCH --job-name=rank_step
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=01:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/rank_by_step_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/rank_by_step_%j.err

# Zero-cost rank control: base abstention rank at the student's commit position
# for each training step. No trained weights required.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/rank_by_step.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --steps 1,2,3,4,5,6,7,8,9,10 --depth 4 --teacher fewshot \
  --out runs/rank_by_step.json
echo "EXIT=$?"
