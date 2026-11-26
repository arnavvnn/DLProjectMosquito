#!/bin/bash
# Bundle metrics + predictions (no model weights) for download:  bash hpc/pack_results.sh
cd "$(dirname "$0")/.."
tar czf ~/mosquito_results.tgz --exclude="*.pt" results/runs results/smoke results/final logs 2>/dev/null
ls -lh ~/mosquito_results.tgz
