#!/bin/bash
# Re-run every model that stops early, with the inner stopping set (D10), and the
# site-grouped cross-validation check (D11). CPU only; three model runs in parallel.
#
#   PYTHON=.venv/Scripts/python bash scripts/rerun_d10_d11.sh
#
# M2 gets no out-of-fold predictions: about an hour per fold scheme on a CPU, and
# it is not part of the candidate final model (mean of M1 and M3).
set -euo pipefail
PYTHON=${PYTHON:-python}
mkdir -p logs
T="--threads 4"
train() { $PYTHON -m mirtar.train "$@"; }

# fast models first (seconds each)
train --model m1_features_gbm --oof 5 --cv split site            > logs/m1_stratified.log 2>&1
train --model m1_features_gbm --split group --oof 5               > logs/m1_group.log 2>&1
train --model m1_without_seed_and_site                                          > logs/m1_without_seed_and_site_stratified.log 2>&1
train --model m1_without_seed_and_site --split group                            > logs/m1_without_seed_and_site_group.log 2>&1
train --model m1_composition_only                                 > logs/m1_composition_only.log 2>&1

# neural models, three at a time
train --model m3_complementarity_cnn --oof 5 --cv split site $T   > logs/m3_stratified.log 2>&1 &
train --model m3_complementarity_cnn --split group --oof 5 $T     > logs/m3_group.log 2>&1 &
train --model m2_cross_attention $T                               > logs/m2_stratified.log 2>&1 &
wait
train --model example_cnn $T                                      > logs/example_stratified.log 2>&1 &
train --model example_cnn --split group $T                        > logs/example_group.log 2>&1 &
wait

# ensembles of M1 and M3 on new out-of-fold predictions
$PYTHON -m mirtar.ensemble --models m1_features_gbm m3_complementarity_cnn --suffix _m1m3 > logs/ensemble_stratified.log 2>&1
$PYTHON -m mirtar.ensemble --models m1_features_gbm m3_complementarity_cnn --split group --suffix _m1m3 > logs/ensemble_group.log 2>&1
echo done
