#!/bin/bash
# Follow-up worker for hpc/ext_runs.tsv. The first job to start smoke-tests every new configuration on real data
# (tiny: --limit 48, 3 steps); real runs start only if all pass. Submit one under course and one under general.
#SBATCH --job-name=mosq_ext
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=logs/ext-%A_%a.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mosquito}"
source hpc/common.sh; source "$VENV/bin/activate"; export HF_HUB_OFFLINE=1
echo "ext worker $SLURM_JOB_ID on $(hostname): $(nvidia-smi -L | head -1)"
if [[ ! -f results/smoke_ext.OK ]]; then
  if mkdir results/smoke_ext.lock 2>/dev/null; then
    echo "=== $(date '+%F %T') smoke test"; rm -rf results/smoke_ext; ok=0
    tiny="--limit 48 --epochs 1 --steps_per_epoch 3 --bs 4 --sweep_n 4 --workers 4"
    for cfg in "klmatch --frac 1.0" "fixmatch --frac 1.0" "oracle --steps_per_epoch 1200" "fixkl" "meanteacher"; do
      name=$(echo "$cfg" | tr -c 'a-z0-9\n' '_')
      if python src/train_ssl.py --arm $cfg $tiny --out results/smoke_ext/$name > logs/smoke_ext_$name.log 2>&1 \
         && [[ -f results/smoke_ext/$name/final.json ]]; then ok=$((ok+1)); echo "smoke $name: OK"
      else echo "smoke $name: FAILED"; tail -5 logs/smoke_ext_$name.log; fi
    done
    (( ok == 5 )) && touch results/smoke_ext.OK || touch results/smoke_ext.FAIL
  else
    echo "waiting for the smoke test run by another worker"
    while [[ ! -f results/smoke_ext.OK && ! -f results/smoke_ext.FAIL ]]; do sleep 20; done
  fi
fi
[[ -f results/smoke_ext.OK ]] || { echo "SMOKE FAILED: not starting real runs"; exit 1; }
echo "=== $(date '+%F %T') smoke passed, starting real runs"
RUNS=hpc/ext_runs.tsv EST_MIN=${EST_MIN:-40} bash hpc/worker.slurm
