#!/bin/bash
#SBATCH --job-name=opsd_onspan
#SBATCH --gpus=4
#SBATCH --partition=gpu
#SBATCH --time=04:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_onspan_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_onspan_%j.err

# ============================================================
# L_ON RE-DESIGN: teacher-prefix-restricted on-policy loss
#
# MOTIVATION (from Job 1780943 α=0.5 diagnosis):
#   L_on on FULL student long-prefix pushes toward CONTINUATION because the
#   teacher itself continues at the student's commit point (top-1=\, p=0.775,
#   abstain tokens p<1e-5). Even at α=0.8 (Job 1781101), a residual 20% L_on
#   may still pull toward override (observed 4→12/16 at α=0.5).
#
# FIX: score L_on only on the teacher-prefix span (first N tokens of each
# student completion, where N = teacher trajectory length = ~528).
# At those positions the student already assigns p=0.96-0.97 to refusal tokens,
# matching the teacher — so L_on and L_teacher point the SAME direction,
# not opposite. This eliminates the directional conflict without touching α.
#
# CONFIG: α=0.5 (same as 1780943), REVERSE KL, greedy teacher, 3 steps.
# Only difference from 1780943: --on_scope teacher_span.
# SINGLE VARIABLE CHANGE.
#
# VERDICT after 3 steps:
#   V1 PASS   abstain > 0 at step 2-3  → fix works, method paper
#   V1 FAIL  + override still rising    → representation bottleneck deeper than
#                                         scope fix, need α=1.0
#   V1 FAIL  + override flat           → direction conflict fixed but magnitude
#                                         insufficient, try longer schedule
# ============================================================
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONFAULTHANDLER=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export TORCH_DISTRIBUTED_TIMEOUT=1200
cd "$ABST_ROOT"
rm -rf runs/teacher_onspan
mkdir -p runs/teacher_onspan
python3 -m torch.distributed.run \
  --tee 3 --log-dir runs/teacher_onspan/rank_logs --redirects 3 \
  --nproc_per_node=4 \
  scripts/opsd_train.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --out_dir runs/teacher_onspan \
  --steps 3 --rollouts 16 --batch_size 4 \
  --max_new_tokens 2048 --lr 1e-6 --temperature 1.0 --depth 4 \
  --seed 42 --teacher fewshot --grad_ckpt --full_ft \
  --alpha 0.5 --teacher_rollouts 2 --teacher_kl reverse \
  --teacher_temperature 0.0 --teacher_candidates 2 \
  --on_scope teacher_span
echo "EXIT=$?"
