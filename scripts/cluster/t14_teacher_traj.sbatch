#!/bin/bash
#SBATCH --job-name=t14_ttraj
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=00:30:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/t14_ttraj_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/t14_ttraj_%j.err
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
MODEL="$MODEL_1B4" python3 scripts/t14_teacher_traj.py
echo "EXIT=$?"
