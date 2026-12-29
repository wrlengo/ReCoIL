#!/bin/bash
#SBATCH --job-name=s4g64
#SBATCH --gpus=4
#SBATCH --partition=gpu
#SBATCH --time=00:15:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/s4g64_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/s4g64_%j.err
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONFAULTHANDLER=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export TORCH_DISTRIBUTED_TIMEOUT=600
cd "$ABST_ROOT"
rm -rf runs/s4g64
python3 -m torch.distributed.run --tee 3 --log-dir runs/s4g64/rank_logs --redirects 3 --nproc_per_node=4 scripts/opsd_train.py --model "$MODEL" --data data/payphone_unans.jsonl --out_dir runs/s4g64 --steps 1 --rollouts 8 --batch_size 4 --max_new_tokens 64 --lr 1e-6 --temperature 1.0 --depth 4 --seed 42 --teacher fewshot --grad_ckpt --full_ft --alpha 0.5 --teacher_rollouts 2 --teacher_kl reverse --teacher_temperature 0.0 --teacher_candidates 2 2>&1
echo "EXIT=$?"
