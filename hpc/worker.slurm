#!/bin/bash
# Worker: claims the next unfinished run in hpc/runs.tsv, trains it, repeats until the queue is
# empty or there isn't time for another run. Preemption-safe (runs resume from their checkpoint).
# Launched by hpc/run_all.sh as an array, 2 workers at a time (student GPU limit).
#SBATCH --job-name=mosq_w
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/worker-%A_%a.out
set -uo pipefail
source hpc/common.sh; source "$VENV/bin/activate"; export HF_HUB_OFFLINE=1
mkdir -p results/runs results/claims
RUNS=${RUNS:-hpc/runs.tsv}    # queue file; hpc/tracks_runs.tsv = SSL + VAE tracks
fails_in_a_row=0
EST_MIN=${EST_MIN:-150}          # minutes one run may need; updated from the smoke test
COMMON_DET="--epochs 10 --steps_per_epoch 600 --bs 16 --workers 7"
COMMON_SP="--epochs 12 --steps_per_epoch 500 --bs 16 --workers 7"
mins_left() { local L; L=$(squeue -h -j "$SLURM_JOB_ID" -o %L); python3 - "$L" <<'PY'
import sys; s=sys.argv[1].strip(); d=0
if "-" in s: d, s = s.split("-"); d = int(d)
p=[int(x) for x in s.split(":")]; p=[0]*(3-len(p))+p
print(d*1440+p[0]*60+p[1])
PY
}
echo "worker $SLURM_JOB_ID on $(hostname) $(nvidia-smi -L | head -1)"
while true; do
  picked=""
  while IFS=$'\t' read -r id args; do
    [[ -z "$id" || "$id" == \#* ]] && continue
    [[ -f "results/runs/$id/final.json" ]] && continue
    n_fail=$(ls -d results/claims/${id}.failed.* 2>/dev/null | wc -l); (( n_fail >= 2 )) && continue   # gave up on this run
    c="results/claims/$id"
    if mkdir "$c" 2>/dev/null; then echo "$SLURM_JOB_ID" > "$c/owner"; picked="$id"; picked_args="$args"; break; fi
    owner=$(cat "$c/owner" 2>/dev/null || echo none)
    if [[ "$owner" == "$SLURM_JOB_ID" ]] || ! squeue -h -j "$owner" 2>/dev/null | grep -q .; then
      echo "$SLURM_JOB_ID" > "$c/owner"; picked="$id"; picked_args="$args"; break; fi
  done < "$RUNS"
  [[ -z "$picked" ]] && { echo "queue empty, exiting"; break; }
  left=$(mins_left); if (( left < EST_MIN )); then echo "only $left min left, releasing $picked"; rm -rf "results/claims/$picked"; break; fi
  [[ "$picked_args" == *"--task species"* ]] && common="$COMMON_SP" || common="$COMMON_DET"
  script=src/train_final.py
  if [[ "$picked_args" == src/*.py* ]]; then script=${picked_args%% *}; picked_args=${picked_args#"$script"}; fi
  [[ "$script" == src/noise_vae.py ]] && common="--workers 7"
  [[ "$picked_args" == *"--steps_per_epoch"* ]] && common=${common/--steps_per_epoch 600/}   # run sets its own step count
  echo "=== $(date '+%F %T') START $picked ($left min left): $picked_args"
  srun python "$script" $picked_args $common --out "results/runs/$picked" >> "results/runs/$picked.log" 2>&1
  rc=$?
  echo "=== $(date '+%F %T') END $picked rc=$rc $(tail -c 300 results/runs/$picked.log | tr '\n' ' ' | cut -c1-200)"
  if [[ $rc -ne 0 && ! -f "results/runs/$picked/final.json" ]]; then
    echo "FAILED $picked"; mv "results/claims/$picked" "results/claims/${picked}.failed.$SLURM_JOB_ID.$(date +%s)" 2>/dev/null
    fails_in_a_row=$((fails_in_a_row + 1))
    (( fails_in_a_row >= 3 )) && { echo "3 failures in a row: something is wrong with the setup, stopping this worker"; break; }
  else
    fails_in_a_row=0
  fi
done
