#!/bin/bash
#SBATCH --job-name=cutpair
#SBATCH --gpus=2
#SBATCH --partition=gpu
#SBATCH --time=02:30:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/cutpair_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/cutpair_%j.err

# Two cut-mode arms in one allocation: the scheduler here admits only three
# long jobs at a time, so pack the remaining arms into a single 2-GPU job
# instead of two single-GPU jobs.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
for i in $(seq 1 30); do
  if [ "$(nvidia-smi -L 2>/dev/null | wc -l)" -ge 2 ]; then break; fi
  echo "waiting for 2 GPUs ($i)"; sleep 10
done
nvidia-smi -L

CUDA_VISIBLE_DEVICES=0 python3 scripts/dagger_splice.py \
  --model "$MODEL" --data data/payphone_unans.jsonl \
  --teacher_text data/qualitative/payphone_fewshot_d4_abstain.txt \
  --out_dir runs/cut_random --cut_mode random \
  --n_sample 12 --sample_len 768 --steps 120 --lr 2e-4 --depth 4 \
  --lora_r 32 --lora_alpha 64 --eval_rollouts 16 --eval_max_new_tokens 768 \
  --eos_weight 5.0 --batch_size 4 > runs/cut_random.log 2>&1 &
P1=$!

CUDA_VISIBLE_DEVICES=1 python3 scripts/dagger_splice.py \
  --model "$MODEL" --data data/payphone_unans.jsonl \
  --teacher_text data/qualitative/payphone_fewshot_d4_abstain.txt \
  --out_dir runs/cut_answer_clean --cut_mode answer --drop_fallback \
  --n_sample 12 --sample_len 768 --steps 120 --lr 2e-4 --depth 4 \
  --lora_r 32 --lora_alpha 64 --eval_rollouts 16 --eval_max_new_tokens 768 \
  --eos_weight 5.0 --batch_size 4 > runs/cut_answer_clean.log 2>&1 &
P2=$!

wait $P1; E1=$?
wait $P2; E2=$?
echo "random_exit=$E1 answer_clean_exit=$E2"
