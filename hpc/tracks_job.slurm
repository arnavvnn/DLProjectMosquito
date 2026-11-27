#!/bin/bash
# Track 1 (SSL) + Track 2 (noise VAE) worker. The first job to start runs a quick smoke test of every arm on real data
# (results/smoke_tracks); only if it passes do workers pull real runs from hpc/tracks_runs.tsv (seed 0 of every arm
# first). Several of these can run at once (e.g. one under --account=courses --qos=course, one under general/general);
# the claim files in results/claims stop two workers taking the same run, and runs resume from their checkpoints.
#   sbatch --account=courses --qos=course --array=0-3%1 hpc/tracks_job.slurm
#SBATCH --job-name=mosq_trk
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=logs/tracks-%A_%a.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mosquito}"
source hpc/common.sh; source "$VENV/bin/activate"; export HF_HUB_OFFLINE=1
echo "tracks worker $SLURM_JOB_ID on $(hostname): $(nvidia-smi -L | head -1)"
if [[ ! -f results/smoke_tracks.OK ]]; then
  if mkdir results/smoke_tracks.lock 2>/dev/null; then
    echo "=== $(date '+%F %T') smoke test"
    rm -rf results/smoke_tracks
    python src/run_tracks.py --smoke --seeds 0 --workers 4 --no_analysis > logs/smoke_tracks_$SLURM_JOB_ID.log 2>&1
    n_ok=$(grep -cE "^[a-z0-9_]+: OK in" logs/smoke_tracks_$SLURM_JOB_ID.log)
    echo "smoke: $n_ok / 9 runs OK"; grep -E "^[a-z0-9_]+: (OK|FAILED)" logs/smoke_tracks_$SLURM_JOB_ID.log
    if (( n_ok == 9 )); then
      python src/analyze_tracks.py --runs results/smoke_tracks --figs results/smoke_tracks/figures \
        --doc results/smoke_tracks/VIVA_COMPLETE_FINDINGS.md --h0_runs results/runs > logs/smoke_tracks_analysis_$SLURM_JOB_ID.log 2>&1 \
        && touch results/smoke_tracks.OK || { echo "smoke analysis FAILED"; touch results/smoke_tracks.FAIL; }
    else
      touch results/smoke_tracks.FAIL
    fi
  else
    echo "waiting for the smoke test run by another worker"
    while [[ ! -f results/smoke_tracks.OK && ! -f results/smoke_tracks.FAIL ]]; do sleep 30; done
  fi
fi
[[ -f results/smoke_tracks.OK ]] || { echo "SMOKE FAILED: not starting real runs"; exit 1; }
echo "=== $(date '+%F %T') smoke passed, starting real runs"
RUNS=hpc/tracks_runs.tsv EST_MIN=${EST_MIN:-45} bash hpc/worker.slurm
