#!/bin/bash
#SBATCH --job-name=opsd_2g_smoke
#SBATCH --gres=gpu:2
#SBATCH --partition=gpu
#SBATCH --time=00:30:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/2gpu_smoke_%j.out

set -e
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
mkdir -p logs runs
python3 -m torch.distributed.run --nproc_per_node=2 --master_port=29513 \
  scripts/opsd_train.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --out_dir runs/2gpu_smoke \
  --steps 1 --rollouts 8 --batch_size 2 \
  --max_new_tokens 64 --grad_ckpt
