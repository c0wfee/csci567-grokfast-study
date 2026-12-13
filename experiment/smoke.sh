#!/usr/bin/env bash
set -euo pipefail
cd /workspace/grokfast-project
for study_seed in 0 99; do
  for study_mode in author_baseline wd_control ema norm; do
    timeout 300 /workspace/kan-env/bin/python -u study.py --tag smoke --mode "$study_mode" --seed "$study_seed" --budget 1000 > "runs/smoke_${study_mode}_seed${study_seed}.log" 2>&1
  done
done
echo SMOKE_COMPLETED
