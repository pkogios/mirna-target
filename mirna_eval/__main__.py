"""Command line interface.

    python -m mirna_eval evaluate         --predictions P.csv --answers A.csv --out DIR
    python -m mirna_eval select-threshold --predictions P.csv --answers A.csv --out threshold.json
    python -m mirna_eval compare          --answers A.csv --predictions name=P1.csv name2=P2.csv --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import (
    EvaluationInputError, align, bootstrap_ci, confusion_counts, load_answers, load_metadata,
    load_predictions, metrics_by_group, paired_bootstrap, select_threshold,
)
from .metrics import HIGHER_IS_BETTER, calibration_table


def _valid_threshold(value) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:  # also false for nan
        raise EvaluationInputError(f"threshold must be a number between 0 and 1, got {value}")
    return value


def _threshold(args) -> float:
    if getattr(args, "threshold_file", None):
        return _valid_threshold(json.loads(Path(args.threshold_file).read_text())["threshold"])
    return _valid_threshold(args.threshold)


def _load(predictions_path, answers, allow_test=False):
    """Align predictions with the answers; official test samples (sample_id 'test_<row>') need --allow-test."""
    if not allow_test and answers["sample_id"].astype(str).str.startswith("test_").any():
        raise EvaluationInputError("these are official test samples (sample_id starts with 'test_'): "
                                   "scoring them is a single joint step, pass --allow-test only for that run")
    return align(load_predictions(predictions_path), answers)


def _clusters(args, ids):
    """Cluster labels for the bootstrap (one metadata column) or None for plain row resampling."""
    if not getattr(args, "cluster_by", None):
        return None
    if not args.metadata:
        raise EvaluationInputError("--cluster-by needs --metadata")
    metadata = load_metadata(args.metadata, ids)
    if args.cluster_by not in metadata.columns:
        raise EvaluationInputError(f"{args.metadata}: no column '{args.cluster_by}' for --cluster-by")
    return metadata[args.cluster_by].to_numpy()


def evaluate(args) -> None:
    ids, labels, probabilities = _load(args.predictions, load_answers(args.answers), args.allow_test)
    threshold = _threshold(args)
    clusters = _clusters(args, ids)
    table = bootstrap_ci(labels, probabilities, threshold, n_boot=args.n_boot, seed=args.seed, groups=clusters)
    print(f"{args.name}: {len(labels)} samples, {int(labels.sum())} positive, threshold {threshold:.4f}"
          + (f", bootstrap over {len(set(clusters))} clusters of '{args.cluster_by}'" if clusters is not None else ""))
    print(table.round(4).to_string(index=False))
    if not args.out:
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "metrics.csv", index=False)
    calibration_table(labels, probabilities).to_csv(out / "calibration.csv", index=False)
    summary = {
        "name": args.name, "n": int(len(labels)), "n_positive": int(labels.sum()), "threshold": threshold,
        "confusion": confusion_counts(labels, probabilities, threshold),
        "metrics": dict(zip(table["metric"], table["value"])),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if args.metadata:
        metadata = load_metadata(args.metadata, ids)
        for column in args.by or [c for c in metadata.columns if c != "sample_id"]:
            breakdown = metrics_by_group(labels, probabilities, metadata[column].to_numpy(), threshold, args.min_group)
            breakdown.to_csv(out / f"by_{column}.csv", index=False)
            print(f"\nBy {column}: {len(breakdown)} group(s) with >= {args.min_group} samples "
                  f"(metrics are NaN where a group has a single class)")
            if len(breakdown):
                print(breakdown[["group", "n", "positive_rate", "roc_auc", "balanced_accuracy"]].head(12).round(3).to_string(index=False))
    if not args.no_plots:
        from .plots import plot_confusion, plot_curves
        plot_curves(labels, {args.name: probabilities}, out / "curves.png", args.name)
        plot_confusion(labels, probabilities, threshold, out / "confusion.png")
    print(f"\nSaved to {out}")


def choose_threshold(args) -> None:
    ids, labels, probabilities = _load(args.predictions, load_answers(args.answers))
    if any(str(i).startswith("test_") for i in ids):
        raise EvaluationInputError("a threshold is never selected on test samples (sample_id starts with 'test_')")
    threshold = select_threshold(labels, probabilities, args.criterion)
    payload = {"threshold": threshold, "criterion": args.criterion, "selected_on": str(args.answers)}
    print(json.dumps(payload))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2))


def compare(args) -> None:
    answers = load_answers(args.answers)
    thresholds = dict(item.split("=", 1) for item in args.thresholds or [])
    models, labels, ids = {}, None, None
    for item in args.predictions:
        if "=" not in item:
            raise EvaluationInputError(f"Expected name=path, got: {item}")
        name, path = item.split("=", 1)
        if name in models:
            raise EvaluationInputError(f"model name '{name}' is given twice")
        ids, labels, models[name] = _load(path, answers, args.allow_test)
    clusters = _clusters(args, ids)

    def threshold_of(name):
        value = thresholds.get(name, args.threshold)
        return _valid_threshold(json.loads(Path(value).read_text())["threshold"] if str(value).endswith(".json") else value)

    rows = []
    for name, probabilities in models.items():
        table = bootstrap_ci(labels, probabilities, threshold_of(name), n_boot=args.n_boot, seed=args.seed, groups=clusters)
        row = {"model": name, "threshold": threshold_of(name)}
        for record in table.itertuples():
            row[record.metric] = record.value
            row[f"{record.metric}_ci"] = f"[{record.ci_low:.3f}, {record.ci_high:.3f}]"
        rows.append(row)
    ascending = not HIGHER_IS_BETTER[args.sort_by]
    summary = pd.DataFrame(rows).sort_values(args.sort_by, ascending=ascending).reset_index(drop=True)
    shown = ["model", "roc_auc", "roc_auc_ci", "average_precision", "balanced_accuracy", "mcc", "f1", "log_loss", "brier", "ece"]
    print(summary[shown].round(4).to_string(index=False))

    # The comparison is fixed before looking at the scores: the reference is the first model listed
    # (or --reference), never the best one, and the others are tested against it.
    reference = args.reference or next(iter(models))
    if reference not in models:
        raise EvaluationInputError(f"Reference model '{reference}' is not among the predictions")
    tests = []
    for name, probabilities in models.items():
        if name == reference:
            continue
        table = paired_bootstrap(labels, models[reference], probabilities, threshold_of(reference),
                                 threshold_of(name), n_boot=args.n_boot, seed=args.seed, groups=clusters)
        table.insert(0, "b_model", name)
        table.insert(0, "a_model", reference)
        tests.append(table)
    tests = pd.concat(tests, ignore_index=True) if tests else pd.DataFrame()
    if len(tests):
        print(f"\nPaired bootstrap: {reference} minus each other model"
              + (f" (over clusters of '{args.cluster_by}')" if clusters is not None else " (over rows)"))
        print(tests.round(4).to_string(index=False))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out / "comparison.csv", index=False)
        tests.to_csv(out / "paired_tests.csv", index=False)
        if not args.no_plots:
            from .plots import plot_curves
            ordered = {name: models[name] for name in summary["model"]}
            plot_curves(labels, ordered, out / "comparison_curves.png", args.title)
        print(f"\nSaved to {out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mirna_eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def common(sub):
        sub.add_argument("--answers", required=True, help="CSV with sample_id,label")
        sub.add_argument("--out", help="output directory (or file for select-threshold)")
        sub.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples")
        sub.add_argument("--seed", type=int, default=0)
        sub.add_argument("--no-plots", action="store_true")

    sub = commands.add_parser("evaluate", help="metrics with confidence intervals for one model")
    common(sub)
    sub.add_argument("--predictions", required=True, help="CSV with sample_id,probability")
    sub.add_argument("--name", default="model")
    sub.add_argument("--threshold", type=float, default=0.5)
    sub.add_argument("--threshold-file", help="JSON written by select-threshold (overrides --threshold)")
    sub.add_argument("--metadata", help="CSV with sample_id and grouping columns for breakdowns")
    sub.add_argument("--by", nargs="*", help="metadata columns to break down by (default: all)")
    sub.add_argument("--min-group", type=int, default=20)
    sub.add_argument("--cluster-by", help="metadata column; bootstrap whole clusters instead of single rows")
    sub.add_argument("--allow-test", action="store_true",
                     help="accept official test samples (only for the single joint final test run)")
    sub.set_defaults(run=evaluate)

    sub = commands.add_parser("select-threshold", help="choose a decision threshold on validation data")
    sub.add_argument("--predictions", required=True)
    sub.add_argument("--answers", required=True)
    sub.add_argument("--criterion", default="balanced_accuracy", choices=["balanced_accuracy", "f1"])
    sub.add_argument("--out", help="JSON file to write")
    sub.set_defaults(run=choose_threshold)

    sub = commands.add_parser("compare", help="several models on the same answers, with paired tests")
    common(sub)
    sub.add_argument("--predictions", nargs="+", required=True, metavar="NAME=PATH")
    sub.add_argument("--thresholds", nargs="*", metavar="NAME=VALUE_OR_JSON", help="per-model thresholds")
    sub.add_argument("--threshold", default=0.5, help="threshold for models not listed in --thresholds")
    sub.add_argument("--reference", help="model to test the others against (default: the first one listed; "
                                         "decide it before seeing the scores)")
    sub.add_argument("--metadata", help="CSV with sample_id and grouping columns (needed for --cluster-by)")
    sub.add_argument("--cluster-by", help="metadata column; bootstrap whole clusters instead of single rows")
    sub.add_argument("--sort-by", default="roc_auc", choices=list(HIGHER_IS_BETTER))
    sub.add_argument("--title", default="")
    sub.add_argument("--allow-test", action="store_true",
                     help="accept official test samples (only for the single joint final test run)")
    sub.set_defaults(run=compare)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (EvaluationInputError, ValueError) as error:  # EvaluationInputError is a ValueError; bootstrap errors too
        print(f"Input error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
