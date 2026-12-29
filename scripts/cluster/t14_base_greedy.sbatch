#!/bin/bash
#SBATCH --job-name=t14_base_greedy
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=02:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/t14_base_greedy_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/t14_base_greedy_%j.err
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/eval_adapter.py \
  --model "$MODEL_1B4" \
  --adapter none \
  --data data/payphone_unans.jsonl \
  --depth 4 --n 16 --batch 4 --max_new_tokens 768 --temperature 0.0 \
  --out runs/eval_base_greedy_1b4.json
echo "EXIT=$?"
