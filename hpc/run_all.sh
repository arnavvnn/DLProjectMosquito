#!/bin/bash
# Submit the whole experiment grid: 8 workers, at most 2 running at once (student limits:
# 2 running / 10 submitted / 12 h). Workers pull runs from hpc/runs.tsv in priority order.
#   bash hpc/run_all.sh            (EST_MIN=<minutes per run> to override the estimate)
cd "$(dirname "$0")/.." && source hpc/common.sh && mkdir -p logs
sbatch --account="$ACCOUNT" --qos="$QOS" --array=0-7%2 --export=ALL,EST_MIN="${EST_MIN:-150}" hpc/worker.slurm
