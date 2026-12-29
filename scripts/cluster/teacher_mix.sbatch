#!/bin/bash
#SBATCH --job-name=opsd_mix
#SBATCH --gpus=4
#SBATCH --partition=gpu
#SBATCH --time=06:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_mix_%j.out

# Teacher-prefix mixed distillation: L = 0.5 * L_onpolicy + 0.5 * L_teacher.
# Full-parameter, lr 1e-6, cap 2048, 8 frozen teacher trajectories per prompt.
# NOTE: no `set -e` — torch.distributed dies on one rank with a Python traceback
# and relies on the parent script surviving to flush stderr from every rank.
# `set -e` was silently killing the batch wrapper, leaving only rank 0's last
# line in the log. `set -x` is cheap insurance for slurm epilogue truncation.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONFAULTHANDLER=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
cd "$ABST_ROOT"
python3 -m torch.distributed.run --nproc_per_node=4 scripts/opsd_train.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --out_dir runs/teacher_mix_a05 \
  --steps 5 --rollouts 32 --batch_size 4 \
  --max_new_tokens 2048 --lr 1e-6 --temperature 1.0 --depth 4 \
  --seed 42 --teacher fewshot --grad_ckpt --full_ft \
  --alpha 0.5 --teacher_rollouts 8 --teacher_kl reverse \
  --teacher_temperature 0.0 --teacher_candidates 8
