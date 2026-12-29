#!/bin/bash
#SBATCH --job-name=opsd_1f
#SBATCH --gpus=4
#SBATCH --partition=gpu
#SBATCH --time=06:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/phase1f_%j.out

# Length arm: same as phase1e (full FT, lr 1e-6, first-15% window), but the
# rollout cap is doubled to 2048 and logits are restricted to completion
# positions. The 1024 arms truncated 66-94% of rollouts.
set -e
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ABST_ROOT"
python3 -m torch.distributed.run --nproc_per_node=4 scripts/opsd_train.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --out_dir runs/phase1f_fullft_cap2048 \
  --steps 5 --rollouts 32 --batch_size 4 \
  --max_new_tokens 2048 --lr 1e-6 --temperature 1.0 --depth 4 \
  --seed 42 --teacher fewshot --grad_ckpt --kl_frac 0.0 0.15 --full_ft
