#!/bin/bash
#SBATCH --job-name=opsd_p1_2g
#SBATCH --gpus=2
#SBATCH --partition=gpu
#SBATCH --time=08:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/phase1_2gpu_%j.out

set -e
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
mkdir -p logs runs
# 2-way data parallel, 16 rollouts per rank, full 2048-token cap
python3 -m torch.distributed.run --nproc_per_node=2 --master_port=29514 \
  scripts/opsd_train.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --out_dir runs/phase1_5step_2gpu \
  --steps 5 --rollouts 32 --batch_size 6 \
  --max_new_tokens 2048 --lr 1e-5 --temperature 1.0 --depth 4 \
  --grad_ckpt
