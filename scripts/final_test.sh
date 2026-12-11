#!/bin/bash
# THE SINGLE FINAL TEST EVALUATION. Do not run this before the models are frozen.
#
# Preconditions (docs/decisions.md D9): all models, the main-model choice (mean of M1 and M3) and
# the threshold (0.5) are committed; the commit hash is written into docs/decisions.md; both group
# members agree. The test file is downloaded by hand with `python scripts/download_data.py --test`.
#
#   bash scripts/final_test.sh --i-know-this-is-the-single-final-run data/AGO2_CLASH_Hejret2023_test.tsv.gz
#
# It predicts with the saved models (artifacts/, made with --save), averages M1 and M3, and scores the
# result and, for reference, M1 and M3 alone with the independent evaluator at the fixed threshold 0.5.
set -euo pipefail
if [[ ${1:-} != "--i-know-this-is-the-single-final-run" || -z ${2:-} ]]; then
  echo "refusing to run: see the header of this script" >&2; exit 1
fi
TEST=$2
PYTHON=${PYTHON:-python}
A=artifacts/stratified
OUT=results/test
mkdir -p "$OUT"
$PYTHON -m mirtar.predict --model $A/m1_features_gbm_seed0.pkl $A/m3_complementarity_cnn_seed0.pkl \
    --data "$TEST" --prefix test --out $OUT/main_predictions.csv --answers-out $OUT/answers.csv
$PYTHON -m mirtar.predict --model $A/m1_features_gbm_seed0.pkl --data "$TEST" --prefix test --out $OUT/m1_predictions.csv
$PYTHON -m mirtar.predict --model $A/m3_complementarity_cnn_seed0.pkl --data "$TEST" --prefix test --out $OUT/m3_predictions.csv
for name in main m1 m3; do
  $PYTHON -m mirna_eval evaluate --predictions $OUT/${name}_predictions.csv --answers $OUT/answers.csv \
      --threshold 0.5 --name "$name" --out $OUT/report_$name
done
