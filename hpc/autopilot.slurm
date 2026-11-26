#!/bin/bash
# Self-driving controller (tiny CPU job). Needs nobody logged in.
#   MODE=launch   (after the smoke test): estimate minutes per run, submit workers + a "continue" controller
#   MODE=continue (after each worker array): resubmit workers while runs remain (max 6 rounds), else analyse + pack
#SBATCH --job-name=mosq_auto
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/autopilot-%j.out
set -uo pipefail
cd "$HOME/mosquito"; source hpc/common.sh; source "$VENV/bin/activate"
MODE=${MODE:-continue}; ROUND=${ROUND:-1}
echo "== autopilot $MODE round $ROUND $(date)"
if [[ "$MODE" == "launch" ]]; then
  EST=$(python - <<'PY'
import json, math
d = json.load(open("results/smoke/final.json")); sec100 = d["log"][0]["sec"]
per_run = sec100 * 60 / 60 + 15          # 6000 steps (=60 x 100) in minutes + evaluation
print(max(30, math.ceil(1.3 * per_run)))
PY
)
  echo "EST_MIN=$EST" | tee results/est_min.txt
else
  EST=$(cut -d= -f2 results/est_min.txt)
fi
left=0
while IFS=$'\t' read -r id args; do
  [[ -z "$id" || "$id" == \#* ]] && continue
  [[ -f "results/runs/$id/final.json" ]] && continue
  n_fail=$(ls -d results/claims/${id}.failed.* 2>/dev/null | wc -l); (( n_fail >= 2 )) && continue
  left=$((left + 1))
done < hpc/runs.tsv
echo "runs left: $left (EST_MIN=$EST)"
if (( left > 0 && ROUND <= 6 )); then
  per_worker=$(( 700 / EST )); (( per_worker < 1 )) && per_worker=1
  nw=$(( (left + per_worker - 1) / per_worker )); (( nw > 7 )) && nw=7; (( nw < 2 )) && nw=2
  rm -f results/claims/*/owner.lock 2>/dev/null
  AJ=$(sbatch --parsable --account="$ACCOUNT" --qos="$QOS" --array=0-$((nw - 1))%2 --export=ALL,EST_MIN="$EST" hpc/worker.slurm)
  echo "submitted worker array $AJ ($nw workers)"
  sbatch --dependency=afterany:"$AJ" --export=ALL,MODE=continue,ROUND=$((ROUND + 1)) hpc/autopilot.slurm
else
  echo "== all runs finished (or round limit reached): analysing"
  python src/analyze_final.py --runs results/runs --out results/final
  bash hpc/pack_results.sh
  date > results/ALL_DONE
fi
