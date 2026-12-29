#!/bin/bash
#SBATCH --job-name=pcd1b4s120
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=06:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/pcd_1b4_s120_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/pcd_1b4_s120_%j.err

# 1.4B PCD arm at the 2.6B schedule (120 steps, same trajectories, cut and EOS
# weight), with the answer-boundary clamp that makes the 1.4B cut strictly
# pre-commitment. Everything else is byte-identical to job 1789095 (t14clamp),
# which differed only in --steps 5.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/dagger_splice.py \
  --model "$MODEL_1B4" \
  --data data/payphone_unans.jsonl \
  --teacher_text data/qualitative/payphone_fewshot_d4_abstain_1b4.txt \
  --out_dir runs/dagger_splice_1b4_clamp_s120 \
  --n_sample 12 --sample_len 768 --steps 120 --lr 2e-4 --depth 4 \
  --lora_r 32 --lora_alpha 64 --eval_rollouts 16 --eval_max_new_tokens 768 \
  --eos_weight 5.0 --batch_size 4 --answer_clamp
echo "EXIT=$?"
