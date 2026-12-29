#!/bin/bash
#SBATCH --job-name=opsd_mix_a1p0
#SBATCH --gpus=4
#SBATCH --partition=gpu
#SBATCH --time=04:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_mix_a1p0_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_mix_a1p0_%j.err

# ============================================================
# α=1.0 PURE-TEACHER RUN — SEMANTICS LOCKED, EXTENDED VERDICT
#
# L = L_teacher ONLY, NO on-policy term.
# Answers: "Can the student model learn refusal ON TEACHER PREFIXES?"
# Does NOT answer H1 (refusal on student's OWN rollouts).
#
# WHY run this AFTER α=0.8 (not before):
#   α=0.8 failing establishes that L_on direction conflict dominates
#   even at only 20% weight. α=1.0 then isolates "pure teacher signal
#   can move the student at all?" — if it CANNOT, representation is
#   the bottleneck; if it CAN, L_on conflict is definitively the issue
#   and we know exactly where to fix it (redesign L_on scope).
#
# α=1.0 SUCCESS DOES NOT TRIGGER H1.
# It triggers: "L_on needs scope redesign" as next step.
# The paper conclusion would be:
#   "Pure-teacher supervision succeeds, but any L_on component at even
#    20% weight pulls the model toward override. Root cause is L_on's
#    directional pull at the student's long-prefix commit point."
#
# Config matches α=0.8 / α=0.5 v2 runs (fast rollout, identical setup).
# ============================================================
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONFAULTHANDLER=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export TORCH_DISTRIBUTED_TIMEOUT=1200
cd "$ABST_ROOT"
rm -rf runs/teacher_mix_a1p0
mkdir -p runs/teacher_mix_a1p0
python3 -m torch.distributed.run \
  --tee 3 --log-dir runs/teacher_mix_a1p0/rank_logs --redirects 3 \
  --nproc_per_node=4 \
  scripts/opsd_train.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --out_dir runs/teacher_mix_a1p0 \
  --steps 3 --rollouts 16 --batch_size 4 \
  --max_new_tokens 2048 --lr 1e-6 --temperature 1.0 --depth 4 \
  --seed 42 --teacher fewshot --grad_ckpt --full_ft \
  --alpha 1.0 --teacher_rollouts 2 --teacher_kl reverse \
  --teacher_temperature 0.0 --teacher_candidates 2
echo "EXIT=$?"
