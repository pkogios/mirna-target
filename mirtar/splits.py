"""Train/validation splits of the official training file.

``stratified``  the split required by the brief: 20% per label, identical to the
                example notebook (same seed, same rows), so results are comparable.
``group``       a stricter split: all pairs whose miRNA shares the same seed
                (nucleotides 2-8, a proxy for the miRNA family computed from the
                sequence alone) are kept on the same side. Validation then
                contains only miRNA families never seen in training.

Inside the training part:

``early_stopping_split``   carves a small stopping set out of the training part, so
                           that early stopping never looks at the validation set.
``cross_validation_folds`` folds for out-of-fold predictions. ``cv="split"`` uses the
                           folds that match the split (as before); ``cv="site"`` keeps
                           similar target sites on one side (``mirtar.sites``), to
                           measure how much a model gains from recognising sites.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .sites import site_group_ids

SPLITS = ("stratified", "group")
CV_SCHEMES = ("split", "site")
STOPPING_FRACTION = 0.10


def seed_family(mirna: pd.Series) -> pd.Series:
    return mirna.str[1:8]


def split_train_validation(table: pd.DataFrame, split: str = "stratified", seed: int = 42):
    """Return (train, validation) as views of ``table`` with the original index."""
    if split == "stratified":
        validation = table.groupby("label").sample(frac=0.20, random_state=seed)
        return table.drop(validation.index), validation.sort_index()
    if split == "group":
        folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        train_rows, validation_rows = next(folds.split(table, table["label"], seed_family(table["mirna"])))
        return table.iloc[train_rows], table.iloc[validation_rows]
    raise ValueError(f"Unknown split '{split}', expected one of {SPLITS}")


def early_stopping_split(train: pd.DataFrame, split: str = "stratified", seed: int = 42,
                         fraction: float = STOPPING_FRACTION):
    """Return (fit, stop): ``stop`` is about ``fraction`` of ``train``, used only to choose when to stop.

    The stopping set holds out whole groups, so that stopping rewards what carries over
    to unseen data, not recognising something already seen in the fitting part:
    ``stratified``: similar target sites (``mirtar.sites``, the rule of Vasilis'
    grouped_cv.py; no site of the stopping set is similar to a site of the fitting part).
    ``group``: seed families, like the outer split.
    """
    if split == "stratified":
        groups = site_group_ids(train["target"])
    elif split == "group":
        groups = seed_family(train["mirna"])
    else:
        raise ValueError(f"Unknown split '{split}', expected one of {SPLITS}")
    folds = StratifiedGroupKFold(n_splits=round(1 / fraction), shuffle=True, random_state=seed)
    fit_rows, stop_rows = next(folds.split(train, train["label"], groups))
    return train.iloc[fit_rows], train.iloc[stop_rows]


def cross_validation_folds(table: pd.DataFrame, split: str = "stratified", n_folds: int = 5, seed: int = 42,
                           cv: str = "split"):
    """Yield (fit_rows, held_out_rows) positions for out-of-fold predictions."""
    if cv == "site":
        folds = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        yield from folds.split(table, table["label"], site_group_ids(table["target"]))
    elif cv != "split":
        raise ValueError(f"Unknown cv scheme '{cv}', expected one of {CV_SCHEMES}")
    elif split == "group":
        folds = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        yield from folds.split(table, table["label"], seed_family(table["mirna"]))
    else:
        folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        yield from folds.split(table, table["label"])
