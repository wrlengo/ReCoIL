#!/bin/bash
#SBATCH --job-name=t14_teacher
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=00:40:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/t14_teacher_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/t14_teacher_%j.err
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
[ -f runs/teacher_gen_check.json ] && cp runs/teacher_gen_check.json runs/teacher_gen_check_2b6.json
MODEL="$MODEL_1B4" python3 scripts/teacher_gen_check.py
mv runs/teacher_gen_check.json runs/teacher_gen_check_1b4.json
echo "EXIT=$?"
