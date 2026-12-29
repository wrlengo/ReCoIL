#!/bin/bash
#SBATCH --job-name=pack
#SBATCH --gpus=3
#SBATCH --partition=gpu
#SBATCH --time=03:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/pack_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/pack_%j.err

# Run a task file on several GPUs inside ONE allocation. The scheduler here
# admits only three long jobs at a time, so shards are packed instead of
# submitted individually.
#   TASKS_FILE : one shell command per line
#   WORKERS    : how many GPUs to use (default: all visible)
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"

W=${WORKERS:-$(nvidia-smi -L | wc -l)}
mapfile -t TASKS < "$TASKS_FILE"
echo "tasks=${#TASKS[@]} workers=$W"

for ((w = 0; w < W; w++)); do
  (
    for ((i = w; i < ${#TASKS[@]}; i += W)); do
      echo "[gpu$w] ${TASKS[$i]}"
      CUDA_VISIBLE_DEVICES=$w bash -c "${TASKS[$i]}"
      echo "[gpu$w] exit=$?"
    done
  ) &
done
wait
echo "ALL DONE"
