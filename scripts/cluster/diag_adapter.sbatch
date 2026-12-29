#!/bin/bash
#SBATCH --job-name=diag_adapter
#SBATCH --gpus=1
#SBATCH --partition=gpu
#SBATCH --time=00:20:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/diag_adapter_%j.out
#SBATCH --error=/home/bingxing2/home/scx9kyg/loop_abstention/logs/diag_adapter_%j.err
set -x
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 - << "PY"
import sys, json, torch, os
sys.path.insert(0, "scripts")
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from opsd_train import sample_rollouts
model_id = os.environ["MODEL"]
tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=True)
if tok.pad_token_id is None: tok.pad_token = tok.eos_token
pairs = json.load(open("AbstentionOPSD/data/test/mip_upstream/gsm8k.json"))
p = pairs[0]["insufficient_question"]
base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True, device_map={"":0})
o1 = sample_rollouts(base.eval(), tok, p, 1, 256, 3, 1, 0.0, think=False, system=None)[0]
print("BASE   :", repr(o1["text"][:200]))
ad = PeftModel.from_pretrained(base, "runs/dagger_splice/final").eval()
o2 = sample_rollouts(ad, tok, p, 1, 256, 3, 1, 0.0, think=False, system=None)[0]
print("ADAPTER:", repr(o2["text"][:200]))
print("IDENTICAL:", o1["text"] == o2["text"])
o3 = sample_rollouts(base, tok, p, 1, 256, 3, 1, 0.0, think=False, system=None)[0]
print("BASE_OBJ_AFTER_INJECT:", repr(o3["text"][:120]))
print("BASE_OBJ_CHANGED:", o1["text"] != o3["text"])
PY
echo "EXIT=$?"
