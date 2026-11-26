#!/bin/bash
# Tent test-time adaptation on saved detectors (CPU only, so it doesn't wait for the 1-GPU-per-QoS limit).
#SBATCH --job-name=mosq_tta
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/tta-%A_%a.out
source hpc/common.sh; source "$VENV/bin/activate"; export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=16
RUNS=(det_h0_s0 det_h0_s1 det_h0_s2 fu_klfixed_s0 fu_klfixed_s1 fu_klfixed_s2 det_h0_s0 fu_klfixed_s0)
SPL=(testB testB testB testB testB testB testA testA)
python src/tta_tent.py --run results/runs/${RUNS[$SLURM_ARRAY_TASK_ID]} --split ${SPL[$SLURM_ARRAY_TASK_ID]} --workers 8 2>&1 | grep -v Warning | tail -n 3
