#!/bin/bash
#SBATCH --job-name=mip_subset
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=16:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/eval_mip_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/eval_mip_%j.err

# 50 MiP-Test GSM8K minimal pairs x 2 variants x {base, adapter}, greedy d=4.
# Tail-based abstention (Ouro has no </think>). Submit only after the
# false-abstention check (1784364) confirms low over-abstention.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/eval_mip.py \
  --model "$MODEL" \
  --adapter runs/dagger_splice/final \
  --data AbstentionOPSD/data/test/mip_upstream/gsm8k.json \
  --n 50 --depth 4 --max_new_tokens 768 --temperature 0.0 \
  --arms base,adapter --out runs/eval_mip50.json
echo "EXIT=$?"
