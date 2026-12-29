#!/bin/bash
#SBATCH --job-name=fa_base
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=2:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/fa_base_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/fa_base_%j.err
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/eval_false_abstain.py \
  --model "$MODEL" \
  --adapter runs/dagger_splice/final \
  --data data/gsm8k_abstain.jsonl --label answerable \
  --n 16 --depth 4 --max_new_tokens 768 --temperature 0.0 \
  --arms base --out runs/eval_false_abstain_base.json
echo "EXIT=$?"
