#!/bin/bash
#SBATCH --job-name=greedy_base
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=00:40:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/eval_adapter_base_greedy_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/eval_adapter_base_greedy_%j.err

# Base-model greedy control: no adapter, same prompt, same 768 cap.
# Decides whether the "36-15 = Wait, re-read" degenerate loop is base behaviour
# or was induced by the splice SFT.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/eval_adapter.py \
  --model "$MODEL" \
  --adapter none \
  --data data/payphone_unans.jsonl \
  --depth 4 --n 16 --batch 4 --max_new_tokens 768 --temperature 0.0 \
  --out runs/eval_base_greedy.json
echo "EXIT=$?"
