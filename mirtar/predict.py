"""Predict with saved models on any file of miRNA-target pairs.

    # one model
    python -m mirtar.predict --model artifacts/stratified/m1_features_gbm_seed0.pkl \
        --data data/AGO2_CLASH_Hejret2023_train.tsv.gz --prefix train --out my_predictions.csv

    # the average of the probabilities of M1 and M3
    python -m mirtar.predict --model artifacts/stratified/m1_features_gbm_seed0.pkl \
        artifacts/stratified/m3_complementarity_cnn_seed0.pkl \
        --data some_pairs.tsv.gz --prefix pairs --out predictions.csv --answers-out answers.csv

``--prefix test`` is the official test set and needs --allow-test: that is one joint step for both
group members (see the test-set policy of the README / WORKFLOW.md), never a routine call.

The input needs the columns noncodingRNA and gene (tab separated, optionally
gzipped). A label column is never used for predicting; with --only-ids only the listed rows are predicted; with --answers-out it is copied to
sample_id,label so that the file can go to the evaluator. Several --model files are averaged.
Output: sample_id,probability with sample_id = <prefix>_<row number>.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd

from .data import validate_pairs


def read_inputs(path, prefix: str, with_label: bool = False) -> pd.DataFrame:
    """Only the two sequence columns (and, if asked, the label for the answers file) are read."""
    columns = ["noncodingRNA", "gene"] + (["label"] if with_label else [])
    table = pd.read_csv(path, sep="\t", compression="infer", usecols=columns)
    table = table.rename(columns={"noncodingRNA": "mirna", "gene": "target"})[["mirna", "target"] + (["label"] if with_label else [])]
    validate_pairs(table, check_duplicates=False)  # predicting needs no duplicate check
    table.insert(0, "sample_id", [f"{prefix}_{i}" for i in table.index])
    return table


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, nargs="+",
                        help="file(s) written by `python -m mirtar.train --save`; several are averaged")
    parser.add_argument("--data", required=True)
    parser.add_argument("--prefix", required=True, help="sample_id prefix, e.g. train or test")
    parser.add_argument("--out", required=True)
    parser.add_argument("--answers-out", help="also write sample_id,label (needs a label column in the input)")
    parser.add_argument("--allow-test", action="store_true",
                        help="needed for --prefix test (official test file): only for the single joint final test run")
    parser.add_argument("--only-ids", help="CSV with a sample_id column; predict only those rows "
                                           "(e.g. results/stratified/validation_answers.csv, to score the validation rows of the training file)")
    args = parser.parse_args(argv)
    if args.prefix == "test" and not args.allow_test:
        parser.error("--prefix test is the official test set: predicting on it is a single joint step, pass --allow-test only for that run")

    table = read_inputs(args.data, args.prefix, with_label=bool(args.answers_out))
    if args.only_ids:
        table = table[table["sample_id"].isin(set(pd.read_csv(args.only_ids, dtype={"sample_id": str})["sample_id"]))]
    probabilities = []
    for path in args.model:
        with open(path, "rb") as handle:  # only load model files you created yourself
            probabilities.append(pickle.load(handle).predict_proba(table))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sample_id": table["sample_id"], "probability": sum(probabilities) / len(probabilities)}).to_csv(args.out, index=False)
    if args.answers_out:
        table[["sample_id", "label"]].to_csv(args.answers_out, index=False)
    print(f"wrote {len(table)} predictions to {args.out}")


if __name__ == "__main__":
    main()
