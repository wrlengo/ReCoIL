#!/bin/bash
#SBATCH --job-name=opsd_1d
#SBATCH --gpus=2
#SBATCH --partition=gpu
#SBATCH --time=06:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/phase1d_%j.out

# Fallback arm: same data / depth / loss as Phase 1c, but full-parameter
# training with FSDP and a smaller learning rate.
set -e
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ABST_ROOT"
python3 -m torch.distributed.run --nproc_per_node=2 scripts/opsd_train.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --out_dir runs/phase1d_fullft_lr1e6_b \
  --steps 5 --rollouts 32 --batch_size 8 \
  --max_new_tokens 1024 --lr 1e-6 --temperature 1.0 --depth 4 \
  --seed 42 --teacher fewshot --grad_ckpt --kl_last_k 128 --full_ft
