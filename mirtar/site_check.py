"""Do the models gain from recognising target sites? Two checks, written before the runs.

    python -m mirtar.site_check --models m1_features_gbm m3_complementarity_cnn ...

1. Cross-validation inside the training part, normal folds against site-grouped folds
   (``python -m mirtar.train ... --oof 5 --cv split site`` writes ``oof_folds.csv``).
   Rule fixed before the numbers were seen (docs/decisions.md, D11): a model "gains
   from site memorisation" when its mean site-grouped ROC-AUC is more than
   ``DROP_LIMIT`` below its mean normal ROC-AUC.
   Each fold chooses its own stopping point inside its own fitting rows (mirtar.train).
2. The validation predictions split by whether the row's site (``similar`` or
   ``exact``, ``mirtar.sites``) also occurs in the rows the models were FITTED on (the
   90% fitting part; the stopping set is not counted as seen). A report only: the
   "new site" slice is small and its rows are not independent. The row "new site
   indicator" scores the yes/no "new site" alone, as a measure of how much the label
   depends on site novelty.
3. ROC-AUC with a bootstrap over groups of similar validation sites (rows of the same
   site group are resampled together), next to the usual bootstrap over rows, because
   rows that share a site are not independent.

Writes results/<split>/site_check/{cv_schemes.csv, combination_cv_folds.csv,
validation_slices.csv, validation_site_bootstrap.csv}.
Nothing is fitted or selected here, and the test file is not read.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import DATA_DIR, load_train
from .sites import site_group_ids, site_seen
from .splits import SPLITS, early_stopping_split, split_train_validation

ROOT = Path(__file__).resolve().parents[1]
DROP_LIMIT = 0.02
DEFINITIONS = ("similar", "exact")


def cv_scheme_table(fold_scores: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean and sd over folds per model and scheme, and the site-minus-split difference."""
    rows = []
    for model, folds in fold_scores.items():
        summary = folds.groupby("cv")[["roc_auc", "pr_auc"]].agg(["mean", "std"])
        if not {"split", "site"} <= set(summary.index):
            raise ValueError(f"{model}: oof_folds.csv needs both cv schemes 'split' and 'site'")
        drop = summary.loc["split", ("roc_auc", "mean")] - summary.loc["site", ("roc_auc", "mean")]
        rows.append({
            "model": model,
            "split_roc_auc": summary.loc["split", ("roc_auc", "mean")], "split_roc_auc_sd": summary.loc["split", ("roc_auc", "std")],
            "site_roc_auc": summary.loc["site", ("roc_auc", "mean")], "site_roc_auc_sd": summary.loc["site", ("roc_auc", "std")],
            "split_pr_auc": summary.loc["split", ("pr_auc", "mean")], "site_pr_auc": summary.loc["site", ("pr_auc", "mean")],
            "roc_auc_drop": drop, "gains_from_sites": bool(drop > DROP_LIMIT),
        })
    return pd.DataFrame(rows)


def combination_fold_table(oof: dict[str, dict[str, pd.Series]], labels: pd.Series,
                           folds: dict[str, np.ndarray]) -> pd.DataFrame:
    """ROC-AUC per fold of each model and of the plain mean of all of them, inside the training part.

    ``oof[cv][model]`` are out-of-fold probabilities (index = training rows in order) and ``folds[cv]``
    the fold that held out each row, as stored next to the predictions. The mean has no fitted weight;
    this re-checks the main model without validation labels (it was suggested by validation scores, see decisions.md D13).
    """
    rows = []
    for cv, by_model in oof.items():
        columns = dict(by_model)
        columns["mean(" + "+".join(by_model) + ")"] = pd.concat(list(by_model.values()), axis=1).mean(axis=1)
        fold_of = np.asarray(folds[cv])
        for fold in sorted(set(fold_of)):
            held = np.flatnonzero(fold_of == fold)
            for model, probabilities in columns.items():
                rows.append({"cv": cv, "fold": int(fold), "model": model,
                             "roc_auc": roc_auc_score(labels.iloc[held], probabilities.iloc[held]),
                             "pr_auc": average_precision_score(labels.iloc[held], probabilities.iloc[held])})
    return pd.DataFrame(rows)


def read_oof(paths: dict[str, Path], sample_ids) -> tuple[dict[str, pd.Series], np.ndarray]:
    """Out-of-fold probabilities of several models and their common fold ids.

    Refuses files that are not in the order of the training part, have no fold column, or were made
    with different folds (e.g. another --oof K or an older run).
    """
    probabilities, folds = {}, None
    for model, path in paths.items():
        table = pd.read_csv(path, dtype={"sample_id": str})
        if list(table["sample_id"]) != list(sample_ids):
            raise ValueError(f"{path} is not in the order of the training part")
        if "fold" not in table or (table["fold"] < 0).any():
            raise ValueError(f"{path} has no complete fold column; re-run mirtar.train with --oof")
        if folds is not None and not np.array_equal(folds, table["fold"].to_numpy()):
            raise ValueError(f"{path} was made with other folds than the other models")
        folds = table["fold"].to_numpy()
        probabilities[model] = table["probability"]
    return probabilities, folds


def site_bootstrap_table(predictions: dict[str, pd.Series], answers: pd.Series, validation_sites: pd.Series,
                         repeats: int = 2000, seed: int = 0) -> pd.DataFrame:
    """ROC-AUC with 95% intervals from a bootstrap over rows and over groups of similar sites."""
    rng = np.random.default_rng(seed)
    labels = answers.to_numpy()
    groups = site_group_ids(validation_sites).to_numpy()
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    row_draws = [rng.integers(0, len(labels), len(labels)) for _ in range(repeats)]
    site_draws = [np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
                  for _ in range(repeats)]
    rows = []
    for model, probabilities in predictions.items():
        scores = probabilities.to_numpy()
        intervals = {}
        for kind, draws in (("rows", row_draws), ("sites", site_draws)):
            values = [roc_auc_score(labels[d], scores[d]) for d in draws if len(set(labels[d])) == 2]
            intervals[kind] = np.percentile(values, [2.5, 97.5])
        rows.append({"model": model, "roc_auc": roc_auc_score(labels, scores),
                     "ci_rows_low": intervals["rows"][0], "ci_rows_high": intervals["rows"][1],
                     "ci_sites_low": intervals["sites"][0], "ci_sites_high": intervals["sites"][1],
                     "site_groups": len(members)})
    return pd.DataFrame(rows)


def validation_slice_table(predictions: dict[str, pd.Series], answers: pd.Series,
                           validation_sites: pd.Series, train_sites) -> pd.DataFrame:
    """ROC-AUC / PR-AUC on all validation rows, rows whose site was seen in fitting, and rows with a new site."""
    rows = []
    for definition in DEFINITIONS:
        seen = pd.Series(site_seen(validation_sites, train_sites, definition), index=validation_sites.index)
        slices = {"all rows": seen | ~seen, "site in train": seen, "new site": ~seen}
        indicator = {"new site indicator": (~seen).astype(float)}
        for model, probabilities in {**predictions, **indicator}.items():
            for name, mask in slices.items():
                labels, scores = answers[mask], probabilities[mask]
                one_class = labels.nunique() < 2
                rows.append({"model": model, "definition": definition, "slice": name, "rows": int(mask.sum()),
                             "share_positive": float(labels.mean()),
                             "roc_auc": np.nan if one_class else roc_auc_score(labels, scores),
                             "pr_auc": np.nan if one_class else average_precision_score(labels, scores)})
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", required=True, help="folders under results/<split>/predictions")
    parser.add_argument("--split", default="stratified", choices=SPLITS)
    parser.add_argument("--combine", nargs="+", help="models whose out-of-fold predictions are averaged (main-model check)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--results-dir", default=ROOT / "results")
    args = parser.parse_args(argv)

    base = Path(args.results_dir) / args.split
    run = lambda model, name: base / "predictions" / model / f"seed{args.seed}" / name
    out = base / "site_check"
    out.mkdir(parents=True, exist_ok=True)

    fold_scores = {m: pd.read_csv(run(m, "oof_folds.csv")) for m in args.models if run(m, "oof_folds.csv").exists()}
    if fold_scores:
        cv_table = cv_scheme_table(fold_scores)
        cv_table.to_csv(out / "cv_schemes.csv", index=False)
        print("== cross-validation inside train: folds of the split vs site-grouped folds")
        print(cv_table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    train, validation = split_train_validation(load_train(args.data_dir), args.split)
    if args.combine:
        schemes = {"split": "oof_predictions.csv", "site": "oof_predictions_site.csv"}
        oof, folds = {}, {}
        for cv, name in schemes.items():
            if all(run(m, name).exists() for m in args.combine):
                oof[cv], folds[cv] = read_oof({m: run(m, name) for m in args.combine}, train["sample_id"])
        combination = combination_fold_table(oof, train["label"].reset_index(drop=True), folds)
        combination.to_csv(out / "combination_cv_folds.csv", index=False)
        summary = combination.groupby(["cv", "model"], sort=False)[["roc_auc", "pr_auc"]].agg(["mean", "std"])
        print("\n== out-of-fold, each model and the plain mean (mean and sd over 5 folds)")
        print(summary.to_string(float_format=lambda v: f"{v:.4f}"))
    validation = validation.set_index("sample_id")
    answers = pd.read_csv(base / "validation_answers.csv", dtype={"sample_id": str}).set_index("sample_id")["label"]
    if set(answers.index) != set(validation.index) or (answers != validation.loc[answers.index, "label"]).any():
        raise ValueError("validation_answers.csv does not match the validation part of this split")
    predictions = {}
    for model in args.models:
        table = pd.read_csv(run(model, "validation_predictions.csv"), dtype={"sample_id": str}).set_index("sample_id")
        predictions[model] = table.loc[answers.index, "probability"]
    # "seen" = in the rows the early-stopping models were fitted on (the stopping set is not seen)
    fit_part, _stop = early_stopping_split(train, args.split)
    validation_sites = validation.loc[answers.index, "target"]
    slices = validation_slice_table(predictions, answers, validation_sites, fit_part["target"])
    slices.to_csv(out / "validation_slices.csv", index=False)
    print(f"\n== validation, split by whether the site also occurs in the {len(fit_part)} fitting rows")
    print(slices.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    bootstrap = site_bootstrap_table(predictions, answers, validation_sites)
    bootstrap.to_csv(out / "validation_site_bootstrap.csv", index=False)
    print("\n== validation ROC-AUC, 95% bootstrap intervals over rows and over similar-site groups")
    print(bootstrap.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
