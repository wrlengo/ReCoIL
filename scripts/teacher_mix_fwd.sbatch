#!/bin/bash
#SBATCH --job-name=opsd_mixfwd
#SBATCH --gpus=4
#SBATCH --partition=gpu
#SBATCH --time=06:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_mix_fwd_%j.out

# Same as teacher_mix_a05, but the teacher term uses forward KL. The on-policy
# term stays reverse KL. See teacher_mix.sbatch for why we drop `set -e`.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONFAULTHANDLER=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
cd "$ABST_ROOT"
python3 -m torch.distributed.run --nproc_per_node=4 scripts/opsd_train.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --out_dir runs/teacher_mix_fwd_a05 \
  --steps 5 --rollouts 32 --batch_size 4 \
  --max_new_tokens 2048 --lr 1e-6 --temperature 1.0 --depth 4 \
  --seed 42 --teacher fewshot --grad_ckpt --full_ft \
  --alpha 0.5 --teacher_rollouts 8 --teacher_kl forward \
  --teacher_temperature 0.0 --teacher_candidates 8
