#!/bin/bash
#SBATCH --job-name=depth1b4s120
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=02:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/depth_1b4_s120_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/depth_1b4_s120_%j.err

# Depth profile of the 120-step 1.4B PCD arm: payphone, d=1..4, temp 1.0, n=8.
# Same protocol as the 5-step arm, so the "five training steps" confound on the
# coherence/refusal onset is removed. Base cells are already on disk
# (runs/eval_depths_1b4.json), adapter cells are the ones measured here.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/eval_depths.py \
  --model "$MODEL_1B4" \
  --adapter runs/dagger_splice_1b4_clamp_s120/final \
  --data data/payphone_unans.jsonl \
  --depths 1,2,3,4 --n 8 --batch 4 --max_new_tokens 768 --temperature 1.0 \
  --out runs/eval_depths_1b4_s120.json
echo "EXIT=$?"
