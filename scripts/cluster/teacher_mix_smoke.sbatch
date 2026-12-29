#!/bin/bash
#SBATCH --job-name=mix_smoke
#SBATCH --gpus=2
#SBATCH --partition=gpu
#SBATCH --time=00:30:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_mix_smoke_%j.out

# Smoke test for the teacher-prefix term: 1 step, 2 rollouts, 2 teacher
# trajectories, 64 new tokens.
set -e
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ABST_ROOT"
python3 -m torch.distributed.run --nproc_per_node=2 scripts/opsd_train.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --out_dir runs/teacher_mix_smoke \
  --smoke --batch_size 2 --lr 1e-6 --depth 4 --seed 42 \
  --teacher fewshot --grad_ckpt --full_ft \
  --alpha 0.5 --teacher_rollouts 2
