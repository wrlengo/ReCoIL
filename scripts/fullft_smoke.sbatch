#!/bin/bash
#SBATCH --job-name=fullft_smoke
#SBATCH --gpus=2
#SBATCH --partition=gpu
#SBATCH --time=00:40:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/fullft_smoke_%j.out

# 2-GPU full-parameter smoke: FSDP FULL_SHARD + frozen teacher copy per rank.
set -e
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 -m torch.distributed.run --nproc_per_node=2 scripts/opsd_train.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --out_dir runs/fullft_smoke \
  --smoke --full_ft --grad_ckpt --kl_last_k 64 --seed 42 --teacher fewshot
