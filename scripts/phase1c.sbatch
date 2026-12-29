#!/bin/bash
#SBATCH --job-name=opsd_1c
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=06:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/phase1c_%j.out

# Arm A: same sample and hyperparameters as Phase 1b, but the reverse KL is
# computed only on the final 128 completion tokens (commitment boundary).
set -e
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/opsd_train.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --out_dir runs/phase1c_last128 \
  --steps 5 --rollouts 32 --batch_size 12 \
  --max_new_tokens 1024 --lr 1e-5 --temperature 1.0 --depth 4 \
  --seed 42 --teacher fewshot --grad_ckpt --kl_last_k 128
