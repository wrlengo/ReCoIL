#!/bin/bash
#SBATCH --job-name=t14depth
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=06:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/t14_depth_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/t14_depth_%j.err
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/eval_depths.py --model "$MODEL_1B4" \
  --adapter runs/dagger_splice_1b4_s5/final --depths 1,2,3,4 --n 8 \
  --out runs/eval_depths_1b4.json
echo "EXIT=$?"
