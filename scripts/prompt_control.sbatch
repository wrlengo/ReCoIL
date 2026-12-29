#!/bin/bash
#SBATCH --job-name=prompt_ctrl
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=01:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/prompt_control_%j.out

set -e
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/prompt_control.py
