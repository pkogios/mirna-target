#!/bin/bash
# Re-run everything that depends on the M1 features after the seed-register fix (44 registers
# instead of 43; D12), plus two checks asked for in review: the composition-only model under
# grouped CV, and seed variance of M1, M3 and their mean.
#
#   PYTHON=.venv/Scripts/python bash scripts/rerun_after_review.sh
#
# M3 is not re-fitted for the main results (it does not use the hand-made features); its
# existing predictions are reused. Only two extra M3 seeds are fitted (about 15 minutes).
set -euo pipefail
PYTHON=${PYTHON:-python}
mkdir -p logs
train() { $PYTHON -m mirtar.train "$@"; }

# extra M3 seeds in the background, in their own results folders (merged below)
for s in 1 2; do
  [[ -d results/stratified/predictions/m3_complementarity_cnn/seed$s && -z ${REFIT_M3_SEEDS:-} ]] && continue  # already there
  train --model m3_complementarity_cnn --seeds $s --threads 4 --results-dir results_seed_tmp$s > logs/m3_seed$s.log 2>&1 &
done

# everything that uses the hand-made features
for split in stratified group; do
  extra=""; [[ $split == stratified ]] && extra="--cv split site" || extra="--cv split"
  train --model m1_features_gbm --split $split --oof 5 $extra --save    > logs/m1_${split}.log 2>&1
  train --model m1_features_gbm --split $split --seeds 1 2 3 4          > logs/m1_${split}_seeds.log 2>&1
  train --model seed_rule --split $split                                 > logs/seed_rule_${split}.log 2>&1
  train --model m1_without_seed_and_site --split $split                  > logs/m1_without_${split}.log 2>&1
done
# composition only, also under grouped CV (does it work only through site recognition?)
train --model m1_composition_only --oof 5 --cv split site                > logs/m1_comp_stratified.log 2>&1
train --model m1_composition_only --split group --oof 5                  > logs/m1_comp_group.log 2>&1

for job in $(jobs -p); do wait "$job" || { echo "a background M3 fit failed, see logs/m3_seed*.log" >&2; exit 1; }; done
for s in 1 2; do   # merge the extra M3 seeds
  [[ -d results_seed_tmp$s ]] || continue
  cp -r results_seed_tmp$s/stratified/predictions/m3_complementarity_cnn/seed$s results/stratified/predictions/m3_complementarity_cnn/
  rm -r results_seed_tmp$s
done

$PYTHON -m mirtar.ensemble --models m1_features_gbm m3_complementarity_cnn --suffix _m1m3 > logs/ensemble_stratified.log 2>&1
$PYTHON -m mirtar.ensemble --models m1_features_gbm m3_complementarity_cnn --split group --suffix _m1m3 > logs/ensemble_group.log 2>&1
$PYTHON -m mirtar.site_check --models m1_features_gbm m3_complementarity_cnn m2_cross_attention example_cnn ensemble_mean_m1m3 \
    --combine m1_features_gbm m3_complementarity_cnn > logs/site_check.log 2>&1
echo done
