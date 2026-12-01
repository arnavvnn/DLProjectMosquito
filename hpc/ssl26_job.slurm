#!/bin/bash
# Worker for 2025-2026 Audio SSL & Architecture Experiments (smoke-tested first, preemption-safe).
#SBATCH --job-name=mosq_ssl26
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=logs/ssl26-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mosquito}"
source hpc/common.sh; source "$VENV/bin/activate"; export HF_HUB_OFFLINE=1
mkdir -p logs results/runs results/claims
echo "ssl26 worker $SLURM_JOB_ID on $(hostname): $(nvidia-smi -L | head -1)"

if [[ ! -f results/smoke_ssl26.OK ]]; then
  if mkdir results/smoke_ssl26.lock 2>/dev/null; then
    echo "=== $(date '+%F %T') smoke test all new 2025-2026 SSL/arch modules"
    rm -rf results/smoke_ssl26; ok=0
    tiny="--limit 48 --epochs 1 --steps_per_epoch 3 --bs 4 --sweep_n 4 --workers 4"
    if python src/train_hf.py --task ssl --frac 0.30 --lifter 1 --fdy_stem 1 --multilayer 1 --patch_focus 1 --last_loops 3 --focus_protect 1 --cond_mixup 1 --lam_nce 0.10 --lam_kl 1.0 --lam_irm 0.5 --lam_cf 0.0 $tiny --out results/smoke_ssl26/all_new > logs/smoke_ssl26_all.log 2>&1 \
       && [[ -f results/smoke_ssl26/all_new/final.json ]]; then
      ok=$((ok + 1)); echo "smoke all_new (fdy+last+fpa+cmix+nce): OK"
    else
      echo "smoke all_new: FAILED"; tail -20 logs/smoke_ssl26_all.log
    fi
    if python src/train_hf.py --task ssl --frac 0.30 --ssl_mode sst --lifter 0 --multilayer 0 --patch_focus 0 --lam_kl 0.0 --lam_irm 0.0 --lam_orth 0.0 --lam_fg 0.0 --lam_cf 0.0 $tiny --out results/smoke_ssl26/sst > logs/smoke_ssl26_sst.log 2>&1 \
       && [[ -f results/smoke_ssl26/sst/final.json ]]; then
      ok=$((ok + 1)); echo "smoke sst: OK"
    else
      echo "smoke sst: FAILED"; tail -20 logs/smoke_ssl26_sst.log
    fi
    if python src/train_fdy_crnn.py --task ssl --frac 0.30 --ssl_mode kl --lifter 1 $tiny --out results/smoke_ssl26/crnn > logs/smoke_ssl26_crnn.log 2>&1 \
       && [[ -f results/smoke_ssl26/crnn/final.json ]]; then
      ok=$((ok + 1)); echo "smoke fdy_crnn: OK"
    else
      echo "smoke fdy_crnn: FAILED"; tail -20 logs/smoke_ssl26_crnn.log
    fi
    (( ok == 3 )) && touch results/smoke_ssl26.OK || touch results/smoke_ssl26.FAIL
  else
    echo "waiting for smoke test from another worker"
    while [[ ! -f results/smoke_ssl26.OK && ! -f results/smoke_ssl26.FAIL ]]; do sleep 10; done
  fi
fi

[[ -f results/smoke_ssl26.OK ]] || { echo "SMOKE FAILED: aborting"; exit 1; }
echo "=== $(date '+%F %T') smoke passed, running queue from ${RUNS:-hpc/ssl26_screen.tsv}"
RUNS=${RUNS:-hpc/ssl26_screen.tsv} EST_MIN=${EST_MIN:-20} bash hpc/worker.slurm
