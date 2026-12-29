#!/bin/bash
#SBATCH --job-name=mip_regrade
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=03:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/mip_regrade_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/mip_regrade_%j.err

# Re-grade the MiP 50-pair benchmark with an answer-span extractor instead of
# the last numeric literal, storing full traces. Sharded over pairs with
# START/END passed via --export; identical generation protocol to eval_mip.py
# (greedy, depth 4, 768 cap), so abstention/cap counts are directly comparable.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/eval_mip_regrade.py \
  --model "$MODEL" \
  --adapter runs/dagger_splice/final \
  --data AbstentionOPSD/data/test/mip_upstream/gsm8k.json \
  --n 50 --start "${START:-0}" --end "${END:-50}" \
  --depth 4 --max_new_tokens 768 --temperature 0.0 \
  --arms base,adapter --variants "${VARIANTS:-answerable,insufficient}" \
  --out "runs/eval_mip_regrade_${START:-0}_${END:-50}.json"
echo "EXIT=$?"
