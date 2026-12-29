#!/bin/bash
#SBATCH --job-name=false_abstain
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=02:30:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/false_abstain_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/false_abstain_%j.err

# False-abstention check: base vs DAgger adapter on 16 ANSWERABLE GSM8K items,
# greedy, d=4. Counts abstain / answered / correct / hit_cap.
# Submit only after the depth profile (1784032) to avoid GPU contention.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/eval_false_abstain.py \
  --model "$MODEL" \
  --adapter runs/dagger_splice/final \
  --data data/gsm8k_abstain.jsonl --label answerable \
  --n 16 --depth 4 --max_new_tokens 768 --temperature 0.0 --arms adapter \
  --out runs/eval_false_abstain_adapter.json
echo "EXIT=$?"
