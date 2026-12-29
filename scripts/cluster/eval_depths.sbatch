#!/bin/bash
#SBATCH --job-name=depth_profile
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=02:30:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/eval_depths_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/eval_depths_%j.err

# Depth profile on payphone: base vs splice adapter at d=1..4, temp 1.0.
# Only submit if the DAgger greedy eval succeeds (abstain_start < commit).
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/eval_depths.py \
  --model "$MODEL" \
  --adapter runs/dagger_splice/final \
  --data data/payphone_unans.jsonl \
  --depths 1,2,3,4 --n 8 --batch 4 --max_new_tokens 768 --temperature 1.0 \
  --out runs/eval_depths_dagger.json
echo "EXIT=$?"
