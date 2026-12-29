#!/bin/bash
#SBATCH --job-name=abx5
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=10:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/ab_extra_s5_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/ab_extra_s5_%j.err
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/eval_abstentionbench.py   --model "$MODEL" --adapter runs/dagger_splice/final   --data AbstentionOPSD/data/test/test_extra_ab.json   --start 200 --end 250 --depth 4 --max_new_tokens 768 --temperature 0.0   --arms base,adapter --out runs/eval_ab_extra_s5.json
echo "EXIT=$?"
