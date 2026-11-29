#!/bin/bash
# Worker for Harmonic-Focus AST experiments (Detection, SSL, and CD-MSC Species).
# Runs a fast 3-config real-data smoke test first, then pulls runs from $RUNS using worker.slurm.
#SBATCH --job-name=mosq_hf
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=logs/hf-%A_%a.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mosquito}"
source hpc/common.sh; source "$VENV/bin/activate"; export HF_HUB_OFFLINE=1
mkdir -p logs results/runs results/claims
echo "hf worker $SLURM_JOB_ID on $(hostname): $(nvidia-smi -L | head -1)"

if [[ ! -f results/smoke_hf.OK ]]; then
  if mkdir results/smoke_hf.lock 2>/dev/null; then
    echo "=== $(date '+%F %T') smoke test (det, ssl, species)"
    rm -rf results/smoke_hf; ok=0
    tiny="--limit 48 --epochs 1 --steps_per_epoch 3 --bs 4 --sweep_n 4 --workers 4"
    for cfg in \
      "det --lifter 1 --multilayer 1 --patch_focus 1 --lam_irm 0.5 --lam_cf 0.5" \
      "ssl --frac 0.30 --lifter 1 --multilayer 1 --patch_focus 1 --lam_irm 0.5 --lam_cf 0.5" \
      "species --lifter 1 --multilayer 1 --patch_focus 1 --cosine_head 1 --lora_top_k 6 --lam_irm 0.5 --lam_cf 0.25 --lam_anchor 0.5 --mmd 0.1"; do
      name=$(echo "$cfg" | awk '{print $1}')
      if python src/train_hf.py --task $cfg $tiny --out results/smoke_hf/$name > logs/smoke_hf_$name.log 2>&1 \
         && [[ -f results/smoke_hf/$name/final.json ]]; then
        ok=$((ok + 1)); echo "smoke $name: OK"
      else
        echo "smoke $name: FAILED"; tail -15 logs/smoke_hf_$name.log
      fi
    done
    (( ok == 3 )) && touch results/smoke_hf.OK || touch results/smoke_hf.FAIL
  else
    echo "waiting for smoke test from another worker"
    while [[ ! -f results/smoke_hf.OK && ! -f results/smoke_hf.FAIL ]]; do sleep 15; done
  fi
fi

[[ -f results/smoke_hf.OK ]] || { echo "SMOKE FAILED: not starting real runs"; exit 1; }
echo "=== $(date '+%F %T') smoke passed, launching queue from ${RUNS:-hpc/hf_screen.tsv}"
RUNS=${RUNS:-hpc/hf_screen.tsv} EST_MIN=${EST_MIN:-40} bash hpc/worker.slurm
