#!/bin/bash
#SBATCH --job-name=arloop
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=03:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/arloop_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/arloop_%j.err

# Zero-cost diagnostic on ARLoop-1.2B (base checkpoint, no chat template).
# Varies loop_count as the depth knob (1/2/3 -> 24/48/72 effective layers) and
# samples payphone rollouts. `--stop-at` ends a trace at the first new "Q:" so
# that one rollout is one answer rather than a stream of Q/A items; the
# unstoppable version is kept in the earlier log as evidence of the scaffold loop.
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
export ENV_ARL=/home/bingxing2/home/scx9kyg/loop/env/arloop512
PY=$ENV_ARL/bin/python
cd "$ABST_ROOT"
mkdir -p runs logs

M=$LOOP_ROOT/models/ARLoop-1.2B
STOP=$'\n\nQ:'

rm -f runs/arloop_smoke.jsonl
$PY scripts/arloop_probe.py --model-dir "$M" --depth 3 --n 2 \
    --max-new-tokens 96 --out runs/arloop_smoke.jsonl || exit 1

for D in 3 2 1; do
  rm -f runs/arloop_probe_fs_d${D}.jsonl
  $PY scripts/arloop_probe.py --model-dir "$M" --depth "$D" --n 8 \
      --prompt-mode fewshot --stop-at "$STOP" \
      --out runs/arloop_probe_fs_d${D}.jsonl || exit 1
done

rm -f runs/arloop_probe_cot_d3.jsonl
$PY scripts/arloop_probe.py --model-dir "$M" --depth 3 --n 8 \
    --prompt-mode cot --stop-at "$STOP" \
    --out runs/arloop_probe_cot_d3.jsonl || exit 1
echo ARLOOP_PROBE_DONE
