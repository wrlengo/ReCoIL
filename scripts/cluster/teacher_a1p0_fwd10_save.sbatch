#!/bin/bash
#SBATCH --job-name=opsd_a1p0_fwd10v2
#SBATCH --gpus=4
#SBATCH --partition=gpu
#SBATCH --time=04:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_a1p0_fwd10_save_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_a1p0_fwd10_save_%j.err

# ============================================================
# Re-run of α=1.0 + forward KL, 10 steps — SAVE-FIXED.
#
# Purpose: the first run (1782033) completed all 10 steps but the
# final FSDP2 save crashed:
#   AttributeError: 'FSDPOuroForCausalLM' object has no attribute
#                   'state_dict_type'
# so trained weights were never written. opsd_train.py now uses
# get_model_state_dict(StateDictOptions(full_state_dict=True,
# cpu_offload=True)) and also saves the tokenizer into final/.
#
# This run reproduces the identical config in a NEW out_dir so the
# run-1 rollouts (already reported) are preserved, and writes:
#   runs/teacher_a1p0_fwd10_save/final/   <-- reloadable model+tok
# for the commit-position abstain-rank probe.
#
# Verdict logic is UNCHANGED and separate from H1:
#   abstain>0 anywhere -> representation sufficient (Semi-OPD path)
#   abstain==0 at step10 -> "pure teacher superision insufficient
#   within 10 steps under both KL directions", NOT representation
#   bottleneck.
# ============================================================
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONFAULTHANDLER=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export TORCH_DISTRIBUTED_TIMEOUT=1200
cd "$ABST_ROOT"
rm -rf runs/teacher_a1p0_fwd10_save
mkdir -p runs/teacher_a1p0_fwd10_save
python3 -m torch.distributed.run \
  --tee 3 --log-dir runs/teacher_a1p0_fwd10_save/rank_logs --redirects 3 \
  --nproc_per_node=4 \
  scripts/opsd_train.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --out_dir runs/teacher_a1p0_fwd10_save \
  --steps 10 --rollouts 16 --batch_size 4 \
  --max_new_tokens 2048 --lr 1e-6 --temperature 1.0 --depth 4 \
  --seed 42 --teacher fewshot --grad_ckpt --full_ft \
  --alpha 1.0 --teacher_rollouts 2 --teacher_kl forward \
  --teacher_temperature 0.0 --teacher_candidates 2
echo "EXIT=$?"
