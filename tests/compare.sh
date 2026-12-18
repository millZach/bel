#!/usr/bin/env bash
# Finite sequence of frozen-policy trials. Keep earlier verified results on rerun.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset FL_ARMOR FL_TOPOLOGY
run() {
 local name="$1"
 if [[ -s evaluation/$name/report.json ]]; then
  echo "EXISTS $name"
  return
 fi
 echo "TEST $name"
 python3 -B tests/heldout.py "$@"
}
fly=runs/fly01/best.npz
run baseline runs/walk01/best.npz
run fly "$fly"
run shuffle runs/shuffle01/best.npz
run muted "$fly" --silence --force 0 18
run newborn runs/fly01/0000.npz --force 0
run rewired "$fly" --ablate relay --force 0
run no-clock "$fly" --ablate cadence --force 0
run no-feedback "$fly" --ablate feedback --force 0
echo "FINISH comparison"
