#!/bin/bash
#SBATCH --job-name=splice_sft
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=02:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/splice_sft_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/splice_sft_%j.err

# Forced-prefix-intervention SFT: cut each student rollout right before the
# answer is first stated, splice the teacher's refusal continuation, and run
# response-only CE. Then evaluate the student's own untruncated rollouts.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/splice_sft.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --rollouts runs/teacher_a1p0_fwd10/rollouts_step10.jsonl \
  --teacher_text data/qualitative/payphone_fewshot_d4_abstain.txt \
  --out_dir runs/splice_sft \
  --steps 120 --lr 2e-4 --depth 4 --lora_r 32 --lora_alpha 64 \
  --eval_rollouts 16 --max_new_tokens 2048
echo "EXIT=$?"
