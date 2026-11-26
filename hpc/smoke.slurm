#!/bin/bash
# GPU check + timing: 100 real training steps and a full evaluation of one detection run.
#SBATCH --job-name=mosq_smoke
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/smoke-%j.out
set -euo pipefail
source hpc/common.sh; source "$VENV/bin/activate"; export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
rm -rf results/smoke
srun python src/train_final.py --task det --weight snr --alpha 0.5 --lam_con 0.1 --epochs 1 --steps_per_epoch 100 --bs 16 --workers 7 --out results/smoke 2>&1 | grep -v Warning
python -c "import json;d=json.load(open('results/smoke/final.json'));print('SMOKE_OK sec_per_100_steps=%.0f testB_pr=%.3f'%(d['log'][0]['sec'],d['testB']['pr_auc']))"
