#!/bin/bash
#SBATCH --job-name=opsd_p1_5
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=08:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/phase1_%j.out

set -e
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
mkdir -p logs runs
python3 scripts/opsd_train.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --out_dir runs/phase1_5step \
  --steps 5 --rollouts 32 --batch_size 12 \
  --max_new_tokens 1024 --lr 1e-5 --temperature 1.0 --depth 4 \
  --grad_ckpt
