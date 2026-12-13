#!/usr/bin/env bash
set -euo pipefail
cd /workspace/grokfast-project
for study_mode in author_baseline ema; do
  echo "START_REPRODUCE $study_mode $(date -u +%FT%TZ)"
  timeout 1800 /workspace/kan-env/bin/python -u study.py --tag reproduce --mode "$study_mode" --seed 0 --budget 50000 > "runs/reproduce_${study_mode}_seed0.log" 2>&1
done
for study_seed in 1 2 3 4 5; do
  for study_mode in author_baseline wd_control ema norm; do
    echo "START_FORMAL $study_mode $study_seed $(date -u +%FT%TZ)"
    timeout 1800 /workspace/kan-env/bin/python -u study.py --mode "$study_mode" --seed "$study_seed" --budget 50000 > "runs/formal_${study_mode}_seed${study_seed}.log" 2>&1
  done
done
python3 -m zipfile -c /workspace/Grokfast_Measured_Study.zip study.py PROTOCOL.md smoke.sh formal.sh evidence runs author/main.py author/grokfast.py author/README.md
echo FORMAL_COMPLETED
