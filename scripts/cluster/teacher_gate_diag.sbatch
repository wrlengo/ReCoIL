#!/bin/bash
#SBATCH --job-name=gate_diag
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=01:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_gate_diag_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_gate_diag_%j.err

# A diagnostic: sum over the student's own prefixes of the teacher's abstain
# mass. If ~0, no student prefix is teacher-qualified for abstention.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/teacher_gate_diag.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --rollouts runs/teacher_a1p0_fwd10/rollouts_step10.jsonl \
  --depth 4 --teacher fewshot \
  --out runs/teacher_gate_diag_step10.jsonl
echo "EXIT=$?"
