#!/bin/bash
#SBATCH --job-name=depth_prof
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=06:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/depth_profile_%j.out

# Usage: sbatch scripts/depth_profile.sbatch <depths> <teacher> <run-name> [dataset]
set -e
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/depth_profile.py \
    --model "$MODEL" \
    --data "${4:-data/gsm8k_abstain_unans.jsonl}" \
    --depths "${1:-4}" \
    --teacher "${2:-fewshot}" \
    --max_new_tokens 1024 \
    --batch_size 8 \
    --out_dir "runs/${3:-phase2a}"
