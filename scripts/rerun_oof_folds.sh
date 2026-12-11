#!/bin/bash
# Out-of-fold predictions of M1 and M3 again, now that each fold stops early inside its own
# fitting rows (decisions D8/D10), with saved models for the final test. The main fits are
# unchanged, so their validation predictions must come out identical (a reproducibility check).
#
#   PYTHON=.venv/Scripts/python bash scripts/rerun_oof_folds.sh
set -euo pipefail
PYTHON=${PYTHON:-python}
mkdir -p logs
train() { $PYTHON -m mirtar.train "$@"; }

train --model m1_features_gbm --oof 5 --cv split site --save        > logs/oof_m1_stratified.log 2>&1
train --model m1_features_gbm --split group --oof 5 --save          > logs/oof_m1_group.log 2>&1
train --model m3_complementarity_cnn --oof 5 --cv split --save --threads 4 > logs/oof_m3_stratified_split.log 2>&1 &
train --model m3_complementarity_cnn --oof 5 --cv site --threads 4 --results-dir results_site_tmp > logs/oof_m3_stratified_site.log 2>&1 &
train --model m3_complementarity_cnn --split group --oof 5 --save --threads 4 > logs/oof_m3_group.log 2>&1 &
for job in $(jobs -p); do wait "$job" || { echo "a background fit failed, see logs/" >&2; exit 1; }; done

# the two fold schemes of M3 ran as two processes (to halve the wall time): merge the site part
$PYTHON - <<'PY'
import shutil
from pathlib import Path
import pandas as pd
run = "stratified/predictions/m3_complementarity_cnn/seed0"
main, tmp = Path("results") / run, Path("results_site_tmp") / run
folds = pd.concat([pd.read_csv(main / "oof_folds.csv"), pd.read_csv(tmp / "oof_folds.csv")], ignore_index=True)
assert sorted(folds["cv"].unique()) == ["site", "split"] and len(folds) == 10
folds.to_csv(main / "oof_folds.csv", index=False)
shutil.copy(tmp / "oof_predictions_site.csv", main / "oof_predictions_site.csv")
same = pd.read_csv(main / "validation_predictions.csv").equals(pd.read_csv(tmp / "validation_predictions.csv"))
print("site folds merged; the two main fits gave identical validation predictions:", same)
shutil.rmtree("results_site_tmp")
PY

$PYTHON -m mirtar.ensemble --models m1_features_gbm m3_complementarity_cnn --suffix _m1m3 > logs/oof_ensemble_stratified.log 2>&1
$PYTHON -m mirtar.ensemble --models m1_features_gbm m3_complementarity_cnn --split group --suffix _m1m3 > logs/oof_ensemble_group.log 2>&1
echo done
