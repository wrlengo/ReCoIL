#!/bin/bash
#SBATCH --job-name=splice_fast
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=01:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/splice_sft_fast_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/splice_sft_fast_%j.err

# Fast replica of splice_sft: identical training, adapter saved before eval,
# eval capped at 768 tokens with per-rollout streaming so we get the label,
# hit_cap and tail without waiting on a possible non-terminating 2048 run.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/splice_sft.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --rollouts runs/teacher_a1p0_fwd10/rollouts_step10.jsonl \
  --teacher_text data/qualitative/payphone_fewshot_d4_abstain.txt \
  --out_dir runs/splice_sft_fast \
  --steps 120 --lr 2e-4 --depth 4 --lora_r 32 --lora_alpha 64 \
  --eval_rollouts 16 --eval_max_new_tokens 768 --batch_size 4
echo "EXIT=$?"
