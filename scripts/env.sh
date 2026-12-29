#!/bin/bash
# Environment for the AbstentionOPSD x LoopLM project on the Paratera cluster.
# Usage: source scripts/env.sh
#
# The Ouro remote-code model targets the transformers 4.5x mask API, so this
# project uses env/ouro455 (transformers 4.55.0), NOT env/ouro (5.20.2).
export ABST_ROOT=/home/bingxing2/home/scx9kyg/loop_abstention
export LOOP_ROOT=/home/bingxing2/home/scx9kyg/loop
export ENV_DIR=$LOOP_ROOT/env/ouro455
export MODEL_2B6=$LOOP_ROOT/models/Ouro-2.6B-Thinking
export MODEL_1B4=$LOOP_ROOT/models/Ouro-1.4B-Thinking

# sentencepiece and sklearn each ship a hashed libgomp; preload both before
# torch allocates static TLS (order matters: sentencepiece first).
_L=""
for _pat in sentencepiece.libs/libgomp scikit_learn.libs/libgomp; do
  _G=$(ls "$ENV_DIR"/lib/python3.10/site-packages/$_pat-*.so* 2>/dev/null | head -1)
  [ -n "$_G" ] && _L="${_L:+$_L:}$_G"
done
[ -n "$_L" ] && export LD_PRELOAD="$_L${LD_PRELOAD:+:$LD_PRELOAD}"

source "$ENV_DIR/bin/activate"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export MODEL=$MODEL_2B6
export ABST_DATA=$ABST_ROOT/data
export ABST_RUNS=$ABST_ROOT/runs
