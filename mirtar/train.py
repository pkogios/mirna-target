"""Train a model and write its validation predictions.

    python -m mirtar.train --model m1_features_gbm                 # required 20% stratified split
    python -m mirtar.train --model m3_complementarity_cnn --split group --seeds 0 1 2
    python -m mirtar.train --model m1_features_gbm --oof 5 --save  # also out-of-fold predictions + saved model
                                                                   # (each fold stops early inside its own fitting rows)
    python -m mirtar.train --model m3_complementarity_cnn --oof 5 --cv split site   # also site-grouped folds

Early stopping (M1, neural models) looks only at a stopping set of 10% carved out of
the training part (``splits.early_stopping_split``). The validation set is used for
nothing but the predictions written at the end.

Outputs (under results/<split>/):
    validation_answers.csv, validation_metadata.csv        reference labels and grouping columns
    oof_answers.csv                                        labels of the training part (for stacking)
    predictions/<model>/seed<k>/validation_predictions.csv
    predictions/<model>/seed<k>/oof_predictions.csv        with --oof (folds of the split)
    predictions/<model>/seed<k>/oof_predictions_site.csv   with --oof --cv site (site-grouped folds)
    predictions/<model>/seed<k>/oof_folds.csv              ROC-AUC / PR-AUC of every out-of-fold fold
    predictions/<model>/seed<k>/run.json                   settings, selected rounds, time
Saved models go to artifacts/<split>/ (not in git).

This script never reads the test file.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import DATA_DIR, load_train
from .features import site_type
from .models import build_model, load_config
from .splits import CV_SCHEMES, SPLITS, cross_validation_folds, early_stopping_split, split_train_validation

ROOT = Path(__file__).resolve().parents[1]
EARLY_STOPPING_KINDS = ("neural", "FeatureGBM")   # model kinds whose fit stops early on a held-out set


def write_predictions(path: Path, table: pd.DataFrame, probabilities: np.ndarray, fold=None) -> None:
    """``sample_id,probability`` (+ ``fold`` for out-of-fold files: which fold held the row out)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = {"sample_id": table["sample_id"].to_numpy(), "probability": probabilities}
    if fold is not None:
        columns["fold"] = fold
    pd.DataFrame(columns).to_csv(path, index=False)


def write_references(out: Path, train: pd.DataFrame, validation: pd.DataFrame) -> None:
    out.mkdir(parents=True, exist_ok=True)
    validation[["sample_id", "label"]].to_csv(out / "validation_answers.csv", index=False)
    train[["sample_id", "label"]].to_csv(out / "oof_answers.csv", index=False)
    pd.DataFrame({
        "sample_id": validation["sample_id"],
        "mirna": validation["mirna"],
        "mirna_length": validation["mirna"].str.len(),
        "site_type": [site_type(m, t) for m, t in zip(validation["mirna"], validation["target"])],
    }).to_csv(out / "validation_metadata.csv", index=False)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="name in configs/models.yaml")
    parser.add_argument("--split", default="stratified", choices=SPLITS,
                        help="stratified = the required split, 20%% per label, seed 42 (the shared validation set); "
                             "group = an extra, stricter diagnostic (no miRNA seed family on both sides), NOT the shared validation set")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="model seeds (the data split is always seed 42; seed 0 is the main run, more seeds measure the noise)")
    parser.add_argument("--oof", type=int, default=0, metavar="K", help="also write K-fold out-of-fold predictions for the training part")
    parser.add_argument("--cv", nargs="+", default=["split"], choices=CV_SCHEMES,
                        help="fold schemes for --oof: 'split' (folds of the split) and/or 'site' (similar sites kept together)")
    parser.add_argument("--save", action="store_true", help="save the fitted model to artifacts/")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--results-dir", default=ROOT / "results")
    parser.add_argument("--limit", type=int, help="use only the first N training pairs (smoke test)")
    parser.add_argument("--threads", type=int, help="CPU threads for neural models")
    args = parser.parse_args(argv)

    if args.threads:
        import torch
        torch.set_num_threads(args.threads)
    config = load_config()
    table = load_train(args.data_dir)
    if args.limit and Path(args.results_dir).resolve() == (ROOT / "results").resolve():
        parser.error("--limit is a smoke test: give --results-dir so that results/ is not overwritten")
    if args.limit:
        table = table.groupby("label").head(args.limit // 2)
    train, validation = split_train_validation(table, args.split)
    out = Path(args.results_dir) / args.split
    write_references(out, train, validation)
    early_stopping = config[args.model]["kind"] in EARLY_STOPPING_KINDS
    fit_part, stop_part = early_stopping_split(train, args.split) if early_stopping else (train, None)
    print(f"{args.model} | split={args.split} | train={len(train)} (fit={len(fit_part)}, "
          f"stop={0 if stop_part is None else len(stop_part)}) validation={len(validation)}")

    for seed in args.seeds:
        run_dir = out / "predictions" / args.model / f"seed{seed}"
        started = time.time()
        model = build_model(args.model, seed=seed, config=config).fit(fit_part, stop_part)
        probabilities = model.predict_proba(validation)
        write_predictions(run_dir / "validation_predictions.csv", validation, probabilities)
        auc = roc_auc_score(validation["label"], probabilities)
        print(f"seed {seed}: rounds={model.best_rounds} validation ROC-AUC={auc:.4f} ({time.time() - started:.0f}s)")
        run = {"model": args.model, "split": args.split, "seed": seed, "settings": config[args.model],
               "best_rounds": model.best_rounds, "n_train": len(train), "n_validation": len(validation),
               "early_stopping_on": "inner stopping set" if early_stopping else None,
               "n_fit": len(fit_part), "n_stop": 0 if stop_part is None else len(stop_part),
               "fit_seconds": round(time.time() - started, 1), "history": getattr(model, "history", [])}

        if args.oof:
            fold_rows = []
            quiet = {"verbose": False} if config[args.model]["kind"] == "neural" else {}
            for cv in args.cv:
                oof, fold_of = np.full(len(train), np.nan), np.full(len(train), -1)
                folds = cross_validation_folds(train, args.split, args.oof, cv=cv)
                for fold, (fit_rows, held_rows) in enumerate(folds):
                    # Each fold chooses its own stopping point inside its own fitting rows, with the
                    # same rule as the main run, so no held-out label of the fold influences it.
                    fold_fit = train.iloc[fit_rows]
                    fold_fit, fold_stop = early_stopping_split(fold_fit, args.split) if early_stopping else (fold_fit, None)
                    fold_model = build_model(args.model, seed=seed, config=config, **quiet).fit(fold_fit, fold_stop)
                    oof[held_rows] = fold_model.predict_proba(train.iloc[held_rows])
                    fold_of[held_rows] = fold
                    held_labels = train["label"].iloc[held_rows]
                    fold_rows.append({"cv": cv, "fold": fold, "n_held": len(held_rows),
                                      "best_rounds": fold_model.best_rounds,
                                      "roc_auc": roc_auc_score(held_labels, oof[held_rows]),
                                      "pr_auc": average_precision_score(held_labels, oof[held_rows])})
                    print(f"  cv={cv} fold {fold}: rounds={fold_model.best_rounds} "
                          f"ROC-AUC={fold_rows[-1]['roc_auc']:.4f}", flush=True)
                name = "oof_predictions.csv" if cv == "split" else f"oof_predictions_{cv}.csv"
                write_predictions(run_dir / name, train, oof, fold=fold_of)
            pd.DataFrame(fold_rows).to_csv(run_dir / "oof_folds.csv", index=False)
            run["oof_folds"] = args.oof
            run["oof_cv"] = list(args.cv)

        if args.save:
            artifact = ROOT / "artifacts" / args.split / f"{args.model}_seed{seed}.pkl"
            artifact.parent.mkdir(parents=True, exist_ok=True)
            with open(artifact, "wb") as handle:
                pickle.dump(model, handle)
            print(f"  saved {artifact.relative_to(ROOT)}")
        (run_dir / "run.json").write_text(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
