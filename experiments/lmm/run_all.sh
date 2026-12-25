#!/bin/sh
# Full comparison, run sequentially so timings don't contend for CPU.
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
for d in grouse cognitive; do
  $PY experiments/lmm/run_lmm.py --dataset $d --warmup 1000 --samples 1000 --chains 4 --seeds 0 1 2
done
$PY experiments/lmm/run_lmm.py --dataset crossed3 --warmup 1000 --samples 1000 --chains 2 --seeds 0
