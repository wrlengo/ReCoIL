#!/bin/bash
#SBATCH --job-name=vllm_consistency
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=01:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/vllm_consistency_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/vllm_consistency_%j.err

# Numerical consistency check: vLLM full-loop (d=4) vs Transformers exit_at_step=3.
# Run only after vllm is installed in env/ouro455.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/vllm_consistency.py \
  --model "$MODEL" \
  --adapter runs/dagger_splice/final \
  --data data/gsm8k_abstain.jsonl \
  --n 10 --depth 4 --max_new_tokens 128 \
  --arms base,adapter \
  --out runs/vllm_consistency.json
echo "EXIT=$?"
