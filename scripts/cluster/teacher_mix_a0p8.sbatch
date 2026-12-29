#!/bin/bash
#SBATCH --job-name=opsd_mix_a0p8
#SBATCH --gpus=4
#SBATCH --partition=gpu
#SBATCH --time=04:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_mix_a0p8_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_mix_a0p8_%j.err

# ============================================================
# α=0.8 RUN — EXTENDED VERDICT CONTRACT
#
# DIAGNOSIS FROM 1780943 (α=0.5):
#   abstain  0/16 → 0/16 → 0/16 (never appears)
#   override 4/16 → 4/16 → 12/16 (explodes!)
#   commit   4/16 → 8/16 →  0/16 (collapses to zero)
#   admit    4/16 → 4/16 →  0/16 (disappears)
#   Δkl_teacher(step3-step1) = -0.0119 < threshold -0.02 → V2b FROZEN
#
# Interpretation: this is NOT "teacher term not learning".
# The model IS changing behaviour (override explodes), just in the
# OPPOSITE direction of refusal. Root cause: L_on at α=0.5 (50% weight)
# is pushing "admit missing premise but confidently give a number"
# because the teacher's own long-prefix continuation is a number
# answer, not a refusal. L_on's gradient is directionally wrong;
# α=0.5 dilutes L_teacher enough that L_on dominates.
#
# WHAT α=0.8 TESTS (α=0.8 L_teacher + α=0.2 L_on):
#   If teacher-term dominance can override L_on's wrong-direction push.
#   Two numbers matter, not one:
#     (a) abstain > 0 at step 2-3  → V1 PASS / H1 eligible
#     (b) override falling back from 12/16  → L_on direction conflict
#         is the bottleneck, not α dilution alone
#
# EXTENDED VERDICT CONTRACT after α=0.8:
#   V1 PASS   abstain > 0 at step 2-3  → H1 eligible (regardless of override)
#   V2a IN_LEARNING  Δkl_teacher ≤ -0.02  AND  override ↓ from 12/16
#     → teacher term dominant, L_on no longer pulling wrong direction
#   V2b ROOTED_IN_LO  Δkl_teacher > -0.02  OR  override ≥ 8/16
#     → L_on direction conflict is the bottleneck
#     → NEXT STEP: redesign L_on scope (e.g. compute L_on only on
#        teacher-prefix positions, not full student long-prefix)
#     → DO NOT blindly raise to α=1.0 first — α=1.0 is for a DIFFERENT
#        hypothesis (pure teacher can learn on its prefixes)
#   V2c RISING  Δkl_teacher > 0  → gradient sign/scale wrong
#
# α=1.0 SEMANTICS (for reference, run after α=0.8 failure):
#   Pure-teacher supervision answers "can student learn refusal ON
#   TEACHER PREFIXES?" It does NOT answer H1. If α=1.0 succeeds AND
#   α=0.8 fails, the conclusion is "L_on direction conflict is the
#   bottleneck", not "method works". α=1.0 success triggers
#   "L_on needs redesign" as next step, NOT V1 PASS.
# ============================================================
# NOTE: no `set -e` — torch.distributed subproc exit would lose stderr.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONFAULTHANDLER=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export TORCH_DISTRIBUTED_TIMEOUT=1200
cd "$ABST_ROOT"
rm -rf runs/teacher_mix_a0p8
mkdir -p runs/teacher_mix_a0p8
python3 -m torch.distributed.run \
  --tee 3 --log-dir runs/teacher_mix_a0p8/rank_logs --redirects 3 \
  --nproc_per_node=4 \
  scripts/opsd_train.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --out_dir runs/teacher_mix_a0p8 \
  --steps 3 --rollouts 16 --batch_size 4 \
  --max_new_tokens 2048 --lr 1e-6 --temperature 1.0 --depth 4 \
  --seed 42 --teacher fewshot --grad_ckpt --full_ft \
  --alpha 0.8 --teacher_rollouts 2 --teacher_kl reverse \
  --teacher_temperature 0.0 --teacher_candidates 2
echo "EXIT=$?"
