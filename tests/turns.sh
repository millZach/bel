#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset FL_ARMOR FL_SPIKE
for pair in "walk01 command-before" "nav01 command-after"; do
 read -r run target <<< "$pair"
 if [[ ! -s evaluation/$target/report.json ]];then
  python3 -B tests/eval_course.py runs/"$run"/best.npz "$target"
 fi
 python3 -B tests/replay.py evaluation/"$target"/*-first.npz --save checks/"$target"-replay.json >logs/"$target"-replay
done
echo FINISH turns
