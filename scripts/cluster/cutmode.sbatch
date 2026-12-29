#!/bin/bash
#SBATCH --job-name=cutmode
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=03:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/cutmode_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/cutmode_%j.err

# Cut-position control: identical teacher tail, LoRA config, 120 steps, EOS 5;
# the only varied factor is where the student prefix is cut.
#   repeat    first repeated 8-gram (article rule, cut 200--317)
#   question  no student prefix (teacher demonstration alone)
#   diagnosis just after the trace first names the missing premise
#   random    drawn from the 12 repetition-onset positions (length-matched)
#   answer    just after the first answer-looking span
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
MODE="${CUT_MODE:-repeat}"
OUT="${OUTDIR:-runs/cut_${MODE}}"
EXTRA=""
if [ "${DROP:-0}" = "1" ]; then EXTRA="--drop_fallback"; fi

# Some allocations come up with the GPU not yet visible; wait for it instead of
# dying on "No CUDA GPUs are available".
for i in $(seq 1 30); do
  if [ "$(nvidia-smi -L 2>/dev/null | wc -l)" -ge 1 ]; then break; fi
  echo "waiting for GPU ($i)"; sleep 10
done
nvidia-smi -L
python3 scripts/dagger_splice.py \
  --model "$MODEL" \
  --data data/payphone_unans.jsonl \
  --teacher_text data/qualitative/payphone_fewshot_d4_abstain.txt \
  --out_dir "$OUT" \
  --cut_mode "$MODE" $EXTRA \
  --n_sample 12 --sample_len 768 --steps 120 --lr 2e-4 --depth 4 \
  --lora_r 32 --lora_alpha 64 --eval_rollouts 16 --eval_max_new_tokens 768 \
  --eos_weight 5.0 --batch_size 4
echo "EXIT=$?"
