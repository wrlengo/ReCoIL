#!/bin/bash
#SBATCH --job-name=opsd_1b
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=06:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/phase1b_%j.out

set -e
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/opsd_train.py \
  --model "$MODEL" \
  --data "${1:-data/payphone_unans.jsonl}" \
  --out_dir "runs/${2:-phase1b_fewshot}" \
  --steps 5 --rollouts 32 --batch_size 12 \
  --max_new_tokens 1024 --lr 1e-5 --temperature 1.0 --depth 4 \
  --seed 42 --teacher fewshot --grad_ckpt
