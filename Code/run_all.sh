#!/bin/bash
# Full benchmark: 34 datasets x 22 methods x 10 outer folds = 7480 tasks. Resumable (finished tasks skipped).
# Usage (from project root): nohup bash Code/run_all.sh >> Results/benchmark.log 2>&1 &
cd "$(dirname "$0")"
PY=${PY:-python}
echo $$ > ../Results/benchmark.pid
exec $PY run_benchmark.py --workers ${WORKERS:-8}
