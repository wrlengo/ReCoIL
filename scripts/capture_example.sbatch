#!/bin/bash
#SBATCH --job-name=capture_ex
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=01:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/capture_example_%j.out

set -e
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/capture_example.py
