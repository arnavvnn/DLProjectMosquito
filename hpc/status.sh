#!/bin/bash
# One-screen progress report:   bash hpc/status.sh
cd "$(dirname "$0")/.."
total=$(grep -vc '^#' "${RUNS:-hpc/runs.tsv}"); done_=$(ls results/runs/*/final.json 2>/dev/null | wc -l)
echo "runs finished: $done_ / $total"; echo "--- queue"; squeue --me -o "%.18i %.9P %.10j %.2t %.10M %.10L %R"
echo "--- running now"; for c in results/claims/*/owner; do [ -f "$c" ] || continue; id=$(basename "$(dirname "$c")"); [ -f "results/runs/$id/final.json" ] || echo "$id: $(grep -o '"epoch": [0-9]*' results/runs/$id.log 2>/dev/null | tail -1)"; done
echo "--- failures"; ls -d results/claims/*.failed.* 2>/dev/null || echo none
echo "--- latest finished"; ls -t results/runs/*/final.json 2>/dev/null | head -5
