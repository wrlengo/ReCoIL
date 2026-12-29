#!/bin/bash
#SBATCH --job-name=opsd_smoke_4gpu
#SBATCH --gpus=4
#SBATCH --partition=gpu
#SBATCH --time=00:30:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/smoke_4gpu_%j.out
#SBATCH --open-mode=append

# DIAGNOSTIC PROBE — 4 GPU, cap=256, steps=1
# Goal: distinguish
#   (a) FSDP2 4-GPU initialization hangs (length-independent)
#       → fix FSDP2 config, NOT sequence length
#   (b) sequence length 2048 OOM / NCCL timeout (256 is fine)
#       → length is the choke point, fix that
# If this hangs too, the bottleneck is FSDP2 4-card setup, not token count.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONFAULTHANDLER=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export TORCH_DISTRIBUTED_TIMEOUT=3600  # 60 min, rule out timeout
cd "$ABST_ROOT"
python3 -m torch.distributed.run --nproc_per_node=4 scripts/opsd_train.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --out_dir runs/smoke_4gpu \
  --steps 1 --rollouts 8 --batch_size 4 \
  --max_new_tokens 256 --lr 1e-6 --temperature 1.0 --depth 4 \
  --seed 42 --teacher fewshot --grad_ckpt --full_ft \
  --alpha 0.5 --teacher_rollouts 2 --teacher_kl reverse \
  --teacher_temperature 0.0 --teacher_candidates 2
