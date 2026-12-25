#!/bin/sh
# Real-data comparison (paper's datasets and priors), run sequentially so
# timings don't contend for CPU. Results -> experiments/lmm/results_real/
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
PY=.venv/bin/python
OUT=experiments/lmm/results_real
for d in grouse_real dillonE1 dutch english gg05 mandarin mandarin2 pupil; do
  $PY experiments/lmm/run_lmm.py --dataset $d --warmup 1000 --samples 1000 --chains 4 --seeds 0 1 2 --out $OUT
done
$PY experiments/lmm/run_lmm.py --dataset eeg --warmup 1000 --samples 1000 --chains 2 --seeds 0 --out $OUT
# ETH: u ~ N(0, 1) with a fixed scale is already non-centered, so centered == noncentered.
$PY experiments/lmm/run_lmm.py --dataset eth --methods centered marginal --warmup 500 --samples 500 --chains 1 --seeds 0 --out $OUT
