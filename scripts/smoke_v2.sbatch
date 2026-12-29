#!/bin/bash
#SBATCH --job-name=opsd_smoke_v2
#SBATCH --gpus=4
#SBATCH --partition=gpu
#SBATCH --time=00:20:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/smoke_v2_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/smoke_v2_%j.err
#SBATCH --open-mode=append

# DIAGNOSTIC PROBE v2 — with traceback FORCED.
# torchrun --tee 3 forces every rank's traceback into the stdout tee;
# --log-dir writes per-rank .log files as insurance.
# 4 GPU, cap=256, steps=1, teacher_rollouts=2 — as before but now
# we WILL get a traceback no matter where it hangs.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONFAULTHANDLER=1
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export TORCH_DISTRIBUTED_TIMEOUT=600   # 10 min — short but visible timeout
cd "$ABST_ROOT"
rm -rf runs/smoke_v2
mkdir -p runs/smoke_v2
python3 -m torch.distributed.run \
  --tee 3 \
  --log-dir runs/smoke_v2/rank_logs \
  --redirects 3 \
  --nproc_per_node=4 \
  scripts/opsd_train.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --out_dir runs/smoke_v2 \
  --steps 1 --rollouts 8 --batch_size 4 \
  --max_new_tokens 256 --lr 1e-6 --temperature 1.0 --depth 4 \
  --seed 42 --teacher fewshot --grad_ckpt --full_ft \
  --alpha 0.5 --teacher_rollouts 2 --teacher_kl reverse \
  --teacher_temperature 0.0 --teacher_candidates 2
echo "=== EXIT: $? ==="
ls -la runs/smoke_v2/ 2>/dev/null
echo "=== err file tail ==="
tail -40 "$SLURM_SUBMIT_DIR/logs/smoke_v2_${SLURM_JOBID}.err" 2>/dev/null || true
