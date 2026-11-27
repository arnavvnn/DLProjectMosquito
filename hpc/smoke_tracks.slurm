#!/bin/bash
# GPU smoke test of the Track 1 / Track 2 scripts on real data: every arm end-to-end on a tiny subset,
# then a 50-step full-size FixMatch run for timing. Outputs go to results/smoke_tracks (not results/runs).
#SBATCH --job-name=mosq_smk2
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/smoke_tracks-%j.out
set -uo pipefail
source hpc/common.sh; source "$VENV/bin/activate"; export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
rm -rf results/smoke_tracks
python src/run_tracks.py --smoke --seeds 0 --workers 4 2>&1 | grep -v Warning
echo "=== timing run"
python src/train_ssl.py --arm fixmatch --seed 0 --limit 2000 --epochs 1 --steps_per_epoch 50 --bs 16 --workers 7 --sweep_n 4 \
  --out results/smoke_tracks/timing_fixmatch 2>&1 | grep -v Warning | grep -E '"epoch"|Error|error|Traceback|FINAL' | cut -c1-400
nvidia-smi --query-gpu=memory.used --format=csv
echo "SMOKE_TRACKS_DONE"
