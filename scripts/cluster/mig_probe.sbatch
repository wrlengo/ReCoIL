#!/bin/bash
#SBATCH --job-name=mig_probe
#SBATCH --partition=gpu_mig
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --output=/home/bingxing2/home/scx9kyg/loop_abstention/logs/mig_probe_%j.out

set -e
source /home/bingxing2/home/scx9kyg/loop_abstention/scripts/env.sh
cd "$ABST_ROOT"
python3 scripts/mig_probe.py
