#!/bin/bash
#SBATCH --job-name=t14calib
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=06:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/t14_calib_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/t14_calib_%j.err
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/eval_false_abstain.py --model "$MODEL_1B4" \
  --adapter runs/dagger_splice_1b4_s5/final --depth 4 --n 16 \
  --arms base,adapter --out runs/eval_false_abstain_1b4.json
echo "EXIT=$?"
