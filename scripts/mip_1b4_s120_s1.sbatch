#!/bin/bash
#SBATCH --job-name=mip1b4s120a
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=04:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/mip_1b4_s120_s1_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/mip_1b4_s120_s1_%j.err

# 1.4B MiP 25 pairs, pairs 0-13, base + 120-step clamped PCD adapter.
# Same protocol as the 5-step shards (jobs 1789364-68): greedy, depth 4, 768 cap.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/eval_mip.py \
  --model "$MODEL_1B4" \
  --adapter runs/dagger_splice_1b4_clamp_s120/final \
  --n 25 --start 0 --end 13 \
  --depth 4 --max_new_tokens 768 --temperature 0.0 \
  --arms base,adapter --out runs/eval_mip_1b4_s120_s1.json
echo "EXIT=$?"
