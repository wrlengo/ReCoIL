#!/bin/bash
#SBATCH --job-name=opsd_p1_4g
#SBATCH --gres=gpu:4
#SBATCH --partition=gpu
#SBATCH --time=06:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/phase1_4gpu_%j.out

set -e
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
mkdir -p logs runs
# 4-way data parallel: 8 rollouts per rank = 32 per step, full 2048-token cap
python3 -m torch.distributed.run --nproc_per_node=4 --master_port=29511 \
  scripts/opsd_train.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --out_dir runs/phase1_5step_4gpu \
  --steps 5 --rollouts 32 --batch_size 6 \
  --max_new_tokens 2048 --lr 1e-5 --temperature 1.0 --depth 4 \
  --grad_ckpt
