#!/bin/bash
#SBATCH --job-name=opsd_smoke
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu
#SBATCH --time=00:40:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/smoke_%j.out

set -e
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
mkdir -p logs runs
python3 scripts/opsd_train.py --model "$MODEL" --out_dir runs/smoke --smoke
