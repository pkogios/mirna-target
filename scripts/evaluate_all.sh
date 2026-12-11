#!/bin/bash
# Evaluate every model that has validation predictions for a split, then compare them.
#
#   bash scripts/evaluate_all.sh [stratified|group] [seed]
#
# Uses only the independent evaluator (mirna_eval) on files in results/.
# Paired tests compare every model with the main model (REFERENCE: the mean of M1 and M3, a choice
# made after validation scores were seen, so the tests are descriptive; decisions.md D13), bootstrapping whole miRNAs (--cluster-by mirna) because rows of one miRNA are not
# independent. The thresholds here are chosen on validation per model and only matter for the
# thresholded metrics; ROC-AUC and average precision do not use them.
set -euo pipefail
SPLIT=${1:-stratified}
SEED=${2:-0}
R=results/$SPLIT
PYTHON=${PYTHON:-python}

predictions=()
thresholds=()
for dir in "$R"/predictions/*/seed"$SEED"; do
    [[ -f $dir/validation_predictions.csv ]] || continue
    name=$(basename "$(dirname "$dir")")
    $PYTHON -m mirna_eval select-threshold --predictions "$dir/validation_predictions.csv" \
        --answers "$R/validation_answers.csv" --out "$dir/threshold.json" > /dev/null
    $PYTHON -m mirna_eval evaluate --predictions "$dir/validation_predictions.csv" \
        --answers "$R/validation_answers.csv" --threshold-file "$dir/threshold.json" \
        --metadata "$R/validation_metadata.csv" --by site_type mirna_length \
        --name "$name" --out "$dir/report" > "$dir/report.txt"
    predictions+=("$name=$dir/validation_predictions.csv")
    thresholds+=("$name=$dir/threshold.json")
done

$PYTHON -m mirna_eval compare --answers "$R/validation_answers.csv" \
    --predictions "${predictions[@]}" --thresholds "${thresholds[@]}" \
    --metadata "$R/validation_metadata.csv" --cluster-by mirna \
    --title "Validation ($SPLIT split)" --out "$R/comparison" --reference "${REFERENCE:-ensemble_mean_m1m3}"
