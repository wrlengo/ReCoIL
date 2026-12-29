#!/bin/bash
#SBATCH --job-name=mip_base_C
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=8:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/mip_base_C_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/mip_base_C_%j.err
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/eval_mip.py \
  --model "$MODEL" \
  --adapter runs/dagger_splice/final \
  --data AbstentionOPSD/data/test/mip_upstream/gsm8k.json \
  --n 50 --start 34 --end 50 --depth 4 --max_new_tokens 768 --temperature 0.0 \
  --arms base --out runs/eval_mip_base_C.json
echo "EXIT=$?"
