#!/bin/bash
# Every number in docs/experiments.md, in the order the results were produced (about 3-4 hours on a
# 12-core CPU without a GPU, most of it M2 and M3). The parts were run one by one; this file is the
# list of them, it has not been run as a single command.
#
#   PYTHON=python bash scripts/reproduce_all.sh
set -euo pipefail
PYTHON=${PYTHON:-python}
$PYTHON scripts/download_data.py                    # training file only
bash scripts/rerun_d10_d11.sh                       # all models, stopping on an inner set (D10)
bash scripts/rerun_oof_folds.sh                     # out-of-fold predictions for M1 and M3, saved models
REFIT_M3_SEEDS=1 bash scripts/rerun_after_review.sh # M1 and ablations after the seed fix (D12), seeds, site check
for split in stratified group; do
  bash scripts/evaluate_all.sh $split
  PYTHONPATH=. $PYTHON scripts/seed_variance.py $split
done
$PYTHON -m mirtar.interpret --split stratified --seed 0
