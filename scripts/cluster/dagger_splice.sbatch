#!/bin/bash
#SBATCH --job-name=dagger_splice
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=02:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/dagger_splice_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/dagger_splice_%j.err

# DAgger-style splice: sample 12 base trajectories, cut each at its first
# repetition onset (token n-gram), splice teacher refusal + EOS, LoRA SFT.
# Eval at temp 1.0 (branch mass) and greedy (mode), reporting refusal/commit
# token positions.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/dagger_splice.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --teacher_text data/qualitative/payphone_fewshot_d4_abstain.txt \
  --out_dir runs/dagger_splice \
  --n_sample 12 --sample_len 768 --steps 120 --lr 2e-4 --depth 4 \
  --lora_r 32 --lora_alpha 64 --eval_rollouts 16 --eval_max_new_tokens 768 \
  --eos_weight 5.0 --batch_size 4
echo "EXIT=$?"
