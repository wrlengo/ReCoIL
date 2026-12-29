#!/bin/bash
#SBATCH --job-name=t14_splice_s5
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=03:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/t14_splice_s5_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/t14_splice_s5_%j.err
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/dagger_splice.py \
  --model "$MODEL_1B4" \
  --data data/payphone_unans.jsonl \
  --teacher_text data/qualitative/payphone_fewshot_d4_abstain_1b4.txt \
  --out_dir runs/dagger_splice_1b4_s5 \
  --n_sample 12 --sample_len 768 --steps 5 --lr 2e-4 --depth 4 \
  --lora_r 32 --lora_alpha 64 --eval_rollouts 16 --eval_max_new_tokens 768 \
  --eos_weight 5.0 --batch_size 4
echo "EXIT=$?"
