#!/bin/bash
#SBATCH --job-name=mip1b4
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=04:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/mip_1b4_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/mip_1b4_%j.err
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
S=$1
E=$2
TAG=$3
python3 scripts/eval_mip.py \
  --model "$MODEL_1B4" \
  --adapter runs/dagger_splice_1b4_clamp_s5/final \
  --n 25 --start "$S" --end "$E" \
  --depth 4 --max_new_tokens 768 --temperature 0.0 \
  --arms base,adapter --out "runs/eval_mip_1b4_${TAG}.json"
