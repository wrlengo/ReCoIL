#!/bin/bash
#SBATCH --job-name=splice_eos
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=01:30:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/splice_sft_eos_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/splice_sft_eos_%j.err

# Same forced-prefix splice SFT, but with an explicit termination signal:
# EOS appended to the teacher refusal suffix and up-weighted 5x in the loss.
# The 768-cap replica without EOS repeated the refusal sentence forever (16/16
# hit cap), so this isolates termination from direction.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/splice_sft.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --rollouts runs/teacher_a1p0_fwd10/rollouts_step10.jsonl \
  --teacher_text data/qualitative/payphone_fewshot_d4_abstain.txt \
  --out_dir runs/splice_sft_eos \
  --steps 120 --lr 2e-4 --depth 4 --lora_r 32 --lora_alpha 64 \
  --eval_rollouts 16 --eval_max_new_tokens 768 --batch_size 4 \
  --eos_weight 5.0
echo "EXIT=$?"
