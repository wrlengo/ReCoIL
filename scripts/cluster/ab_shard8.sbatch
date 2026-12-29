#!/bin/bash
#SBATCH --job-name=ab_shard8
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=10:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/ab_shard8_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/ab_shard8_%j.err
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/eval_abstentionbench.py \
  --model "$MODEL" \
  --adapter runs/dagger_splice/final \
  --data AbstentionOPSD/data/test/test_744.json \
  --start 344 --end 424 --depth 4 --max_new_tokens 768 --temperature 0.0 \
  --arms base,adapter --out runs/eval_ab_shard8.json
echo "EXIT=$?"
