#!/bin/bash
#SBATCH --job-name=cutmip
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=03:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/cutmip_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/cutmip_%j.err

# Held-out transfer of each cut-position arm: MiP pairs 0--24, both variants,
# greedy, depth 4, 768 cap. Same protocol as the published MiP evaluation.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
MODE="${CUT_MODE:-repeat}"
python3 scripts/eval_mip.py \
  --model "$MODEL" \
  --adapter "runs/cut_${MODE}/final" \
  --data AbstentionOPSD/data/test/mip_upstream/gsm8k.json \
  --n 25 --start 0 --end 25 --depth 4 \
  --max_new_tokens 768 --temperature 0.0 --arms adapter \
  --out "runs/eval_mip_cut_${MODE}.json"
echo "EXIT=$?"
