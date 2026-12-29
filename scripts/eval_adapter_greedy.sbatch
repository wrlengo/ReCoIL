#!/bin/bash
#SBATCH --job-name=greedy_eos
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=01:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/eval_adapter_greedy_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/eval_adapter_greedy_%j.err

# Greedy control for the EOS-weighted splice adapter: same adapter, temp=0.
# Separates sampling variance from training-coverage failure.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/eval_adapter.py \
  --model "$MODEL" \
  --adapter runs/splice_sft_eos/final \
  --data data/payphone_unans.jsonl \
  --depth 4 --n 16 --batch 4 --max_new_tokens 768 --temperature 0.0 \
  --out runs/eval_eos_greedy.json
echo "EXIT=$?"
