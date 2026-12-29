#!/bin/bash
#SBATCH --job-name=depth_abst
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=02:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_depth_abstain_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/teacher_depth_abstain_%j.err

# C precondition: abstention rate of the few-shot teacher at depths 1..4 on the
# unanswerable GSM8K subset. If d=1 ~0, the annealing curriculum has no
# upstream signal.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/teacher_depth_abstain.py \
  --model "$MODEL" \
  --data data/gsm8k_abstain_unans.jsonl \
  --depths 1,2,3,4 --limit 32 --batch 8 --max_new_tokens 512 \
  --teacher fewshot \
  --out runs/teacher_depth_abstain_n32.jsonl
echo "EXIT=$?"
