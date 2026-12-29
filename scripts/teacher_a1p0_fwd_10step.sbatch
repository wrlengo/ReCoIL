#!/bin/bash
#SBATCH --job-name=opsd_a1p0_fwd10
#SBATCH --gpus=4
#SBATCH --partition=gpu
#SBATCH --time=04:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_a1p0_fwd10_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_a1p0_fwd10_%j.err

# ============================================================
# MINIMAL REPRESENTATION TEST: α=1.0 + forward KL + 10 steps
#
# TWO QUESTIONS THIS RUN ANSWERS:
#   Q1: Does pure teacher supervision ever produce abstention?
#       (representation bottleneck if still 0/16 at step 10)
#   Q2: Does forward KL (mass-covering, not mode-seeking) help
#       over reverse KL on teacher trajectories?
#
# VERDICT (separate from H1 — this is pure-teacher only):
#   - abstain > 0 at any step 2-10: representation IS sufficient.
#     Next: two-stage pipeline (off-policy teacher SFT → short-trajectory on-policy)
#     Semi-OPD is the method-level exit.
#   - abstain still 0/16 at step 10: representation bottleneck.
#     Single-sample OPSD cannot teach abstention to this LoopLM.
#
# CONFIG: α=1.0 (no L_on), forward KL on teacher trajs, 10 steps,
# teacher_rollouts=2, greedy teacher (528-token refusal).
# No L_on means gen+train per-step is identical to previous α=1.0 run
# (~12min/step gen + ~30s train = ~13min/step × 10 = ~2.2h total).
# ============================================================
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONFAULTHANDLER=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export TORCH_DISTRIBUTED_TIMEOUT=1200
cd "$ABST_ROOT"
rm -rf runs/teacher_a1p0_fwd10
mkdir -p runs/teacher_a1p0_fwd10
python3 -m torch.distributed.run \
  --tee 3 --log-dir runs/teacher_a1p0_fwd10/rank_logs --redirects 3 \
  --nproc_per_node=4 \
  scripts/opsd_train.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --out_dir runs/teacher_a1p0_fwd10 \
  --steps 10 --rollouts 16 --batch_size 4 \
  --max_new_tokens 2048 --lr 1e-6 --temperature 1.0 --depth 4 \
  --seed 42 --teacher fewshot --grad_ckpt --full_ft \
  --alpha 1.0 --teacher_rollouts 2 --teacher_kl forward \
  --teacher_temperature 0.0 --teacher_candidates 2
echo "EXIT=$?"
