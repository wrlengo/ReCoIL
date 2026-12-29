#!/bin/bash
#SBATCH --job-name=opsd_1e
#SBATCH --gpus=4
#SBATCH --partition=gpu
#SBATCH --time=06:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/phase1e_%j.out

# Position arm: identical to phase1d (full FT, lr 1e-6, 4 GPUs) but the reverse
# KL is computed on the first 15% of the completion, where the per-decile KL
# profile (step 1-2 of phase1d) peaks.
set -e
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ABST_ROOT"
python3 -m torch.distributed.run --nproc_per_node=4 scripts/opsd_train.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --out_dir runs/phase1e_fullft_first15 \
  --steps 5 --rollouts 32 --batch_size 8 \
  --max_new_tokens 1024 --lr 1e-6 --temperature 1.0 --depth 4 \
  --seed 42 --teacher fewshot --grad_ckpt --kl_frac 0.0 0.15 --full_ft
