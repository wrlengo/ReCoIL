#!/bin/bash
#SBATCH --job-name=opsd_mix_a05
#SBATCH --gpus=4
#SBATCH --partition=gpu
#SBATCH --time=04:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_mix_a05_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_mix_a05_%j.err

# REVISED 2026-12-09: learned from 3 cancelled runs
#   - train IS running, just SLOW: smoke cap=64 step 1 train_s=19.9s,
#     formal cap=2048 scales ~512× without grad_ckpt → ~10000s=2.8h/step.
#   - Reduce rollouts 32→16 and teacher_rollouts 8→2 to cut train work by 4×
#     (teacher term still present but 2 trajs per prompt instead of 8).
#     Decision semantics unchanged: teacher_len still ~579 token, just fewer copies.
#   - grad_ckpt stays on: cap=2048 full-param FSDP2 will OOM otherwise.
#   - Save checkpoint uses FSDP2 raw.state_dict_type("full","unshard") —
#     does NOT depend on NCCL allgather_into_tensor_coalesced which this
#     cluster's NCCL doesn't support (smoke 1780923 died here at step 1 end).
#   - steps=3 instead of 5: verdict needs step 2-3, steps 4-5 are redundant.
#   - wall time 4h: step 1 ≈46min, steps 2-3 ≈21min each, save ≈20min.

set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONFAULTHANDLER=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export TORCH_DISTRIBUTED_TIMEOUT=1200   # 20min per collective, longer than train step
cd "$ABST_ROOT"
rm -rf runs/teacher_mix_a05
mkdir -p runs/teacher_mix_a05
python3 -m torch.distributed.run \
  --tee 3 --log-dir runs/teacher_mix_a05/rank_logs --redirects 3 \
  --nproc_per_node=4 \
  scripts/opsd_train.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --out_dir runs/teacher_mix_a05 \
  --steps 3 --rollouts 16 --batch_size 4 \
  --max_new_tokens 2048 --lr 1e-6 --temperature 1.0 --depth 4 \
  --seed 42 --teacher fewshot --grad_ckpt --full_ft \
  --alpha 0.5 --teacher_rollouts 2 --teacher_kl reverse \
  --teacher_temperature 0.0 --teacher_candidates 2
echo "EXIT=$?"
