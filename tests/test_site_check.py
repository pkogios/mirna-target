"""Tests of the inner early-stopping set, the site grouping and the site check (D10, D11)."""
import numpy as np
import pandas as pd
import pytest

from mirtar import splits, train as train_script
from mirtar.site_check import cv_scheme_table, validation_slice_table
from mirtar.sites import similar_sites, site_group_ids, site_seen
from mirtar.testing import synthetic_pairs

RNG = np.random.default_rng(1)
SITE = "".join(RNG.choice(list("ACGT"), 50))


def mutate(site, positions):
    swap = {"A": "C", "C": "G", "G": "T", "T": "A"}
    letters = list(site)
    for p in positions:
        letters[p] = swap[letters[p]]
    return "".join(letters)


def shift(site, by):
    filler = "".join(RNG.choice(list("ACGT"), by))
    return site[by:] + filler          # the same site moved `by` nt to the left


# ---------- early stopping set ----------

@pytest.mark.parametrize("split", splits.SPLITS)
def test_stopping_set_is_a_small_reproducible_part_of_train(split):
    table = synthetic_pairs(600)
    train, validation = splits.split_train_validation(table, split)
    fit, stop = splits.early_stopping_split(train, split)
    again = splits.early_stopping_split(train, split)[1]
    assert list(stop.index) == list(again.index)
    assert set(fit.index) | set(stop.index) == set(train.index) and not set(fit.index) & set(stop.index)
    assert not set(stop.index) & set(validation.index)
    assert 0.05 < len(stop) / len(train) < 0.15
    if split == "group":
        assert not set(splits.seed_family(fit["mirna"])) & set(splits.seed_family(stop["mirna"]))
    else:
        assert not similar_sites(stop["target"], fit["target"]).any()


# ---------- similar sites (rule of Vasilis' grouped_cv.py) ----------

def test_similar_site_rule():
    four_changes = mutate(SITE, [3, 15, 27, 40])           # 46/50 equal = 92% > 90%: similar
    five_changes = mutate(SITE, [3, 15, 27, 40, 48])       # 45/50 = 90%, not MORE than 90%: not similar
    candidates = [SITE, four_changes, five_changes, shift(SITE, 3), shift(SITE, 6)]
    assert similar_sites([SITE], candidates)[0].tolist() == [True, True, False, True, False]


def test_similar_sites_are_grouped_through_chains_and_independent_of_row_order():
    a = SITE
    b = mutate(a, [1, 10, 20, 30])                          # a ~ b
    c = mutate(b, [5, 15, 25, 35])                          # b ~ c, but a and c differ at 8 positions
    other = "".join(RNG.choice(list("ACGT"), 50))
    assert not similar_sites([a], [c])[0, 0]
    ids = site_group_ids([a, b, c, other, a])
    assert ids[0] == ids[1] == ids[2] == ids[4] != ids[3]
    reordered = site_group_ids([other, c, a, b, a])
    assert reordered[2] == ids[0] and reordered[0] == ids[3]


def test_site_seen():
    reference = [SITE, "A" * 50]
    sites = [SITE, mutate(SITE, [2, 9]), "C" * 50]
    assert site_seen(sites, reference, "exact").tolist() == [True, False, False]
    assert site_seen(sites, reference, "similar").tolist() == [True, True, False]


def test_site_folds_keep_similar_sites_on_one_side():
    table = synthetic_pairs(300)
    sites = list(table["target"])
    for i in range(0, 60, 3):                               # make families of similar sites
        sites[i + 1] = mutate(sites[i], [7])
        sites[i + 2] = shift(sites[i], 2)
    table["target"] = sites
    groups = site_group_ids(table["target"]).to_numpy()
    folds = list(splits.cross_validation_folds(table, "stratified", 5, cv="site"))
    assert len(folds) == 5
    held_all = np.concatenate([held for _, held in folds])
    assert sorted(held_all) == list(range(len(table)))
    for fit, held in folds:
        assert not set(groups[fit]) & set(groups[held])
        assert not similar_sites(table["target"].iloc[held], table["target"].iloc[fit]).any()
    with pytest.raises(ValueError):
        list(splits.cross_validation_folds(table, "stratified", 5, cv="nope"))


# ---------- the training script never stops on validation ----------

def test_training_never_shows_the_validation_set_to_fit(tmp_path, monkeypatch):
    table = synthetic_pairs(400).drop(columns="sample_id")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    table.rename(columns={"mirna": "noncodingRNA", "target": "gene"}).to_csv(
        data_dir / "AGO2_CLASH_Hejret2023_train.tsv.gz", sep="\t", index=False)
    seen = []
    real_build = train_script.build_model

    def recording_build(*args, **kwargs):
        model = real_build(*args, **kwargs)
        real_fit = model.fit

        def fit(train, stopping=None):
            seen.append((set(train["sample_id"]), None if stopping is None else set(stopping["sample_id"])))
            return real_fit(train, stopping)
        model.fit = fit
        return model

    monkeypatch.setattr(train_script, "build_model", recording_build)
    train_script.main(["--model", "m1_features_gbm", "--data-dir", str(data_dir), "--results-dir", str(tmp_path / "r"),
                       "--oof", "3", "--cv", "split", "site"])
    run = tmp_path / "r" / "stratified"
    validation_ids = set(pd.read_csv(run / "validation_answers.csv")["sample_id"])
    assert len(seen) == 1 + 3 + 3
    for fitted, stopped in seen:
        assert not fitted & validation_ids
        assert stopped is None or not stopped & validation_ids
    assert seen[0][1] is not None                           # the main fit did stop early, on the inner set
    folds = pd.read_csv(run / "predictions" / "m1_features_gbm" / "seed0" / "oof_folds.csv")
    assert sorted(folds["cv"].unique()) == ["site", "split"] and len(folds) == 6
    fold_calls = iter(seen[1:])
    for name in ("oof_predictions.csv", "oof_predictions_site.csv"):
        oof = pd.read_csv(run / "predictions" / "m1_features_gbm" / "seed0" / name)
        assert oof["probability"].notna().all() and len(oof) == 320
        assert sorted(oof["fold"].unique()) == [0, 1, 2]
        for fold in range(3):
            fitted, stopped = next(fold_calls)
            held = set(oof.loc[oof["fold"] == fold, "sample_id"])
            assert stopped is not None                          # each fold stops early on its own rows
            assert not held & fitted and not held & stopped and not fitted & stopped


# ---------- the report tables ----------

def test_cv_scheme_table_applies_the_drop_rule():
    folds = pd.DataFrame({"cv": ["split"] * 2 + ["site"] * 2, "fold": [0, 1, 0, 1],
                          "roc_auc": [0.90, 0.90, 0.87, 0.87], "pr_auc": [0.9, 0.9, 0.88, 0.88]})
    steady = folds.assign(roc_auc=[0.90, 0.90, 0.89, 0.89])
    table = cv_scheme_table({"memorises": folds, "steady": steady}).set_index("model")
    assert table.loc["memorises", "gains_from_sites"] and not table.loc["steady", "gains_from_sites"]
    assert table.loc["memorises", "roc_auc_drop"] == pytest.approx(0.03)


def test_validation_slices_cover_seen_and_new_sites():
    sites = pd.Series([SITE, SITE, "C" * 50, "G" * 50], index=list("abcd"))
    answers = pd.Series([1, 0, 1, 0], index=list("abcd"))
    perfect = pd.Series([0.9, 0.1, 0.8, 0.2], index=list("abcd"))
    table = validation_slice_table({"m": perfect}, answers, sites, [SITE])
    exact = table[(table["definition"] == "exact") & (table["model"] == "m")].set_index("slice")
    novelty = table[(table["definition"] == "exact") & (table["model"] == "new site indicator")]
    assert novelty.set_index("slice").loc["all rows", "roc_auc"] == 0.5     # c,d new (1 pos, 1 neg)
    assert exact.loc["all rows", "rows"] == 4 and exact.loc["site in train", "rows"] == 2
    assert exact.loc["new site", "roc_auc"] == 1.0


def test_combination_fold_table_scores_each_model_and_the_mean():
    from mirtar.site_check import combination_fold_table
    labels = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])
    good = pd.Series([0.1, 0.9, 0.2, 0.8, 0.1, 0.9, 0.2, 0.8])
    noisy = pd.Series([0.6, 0.4, 0.2, 0.8, 0.6, 0.4, 0.2, 0.8])
    folds = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    table = combination_fold_table({"split": {"a": good, "b": noisy}}, labels, {"split": folds})
    assert len(table) == 2 * 3
    mean_rows = table[table["model"] == "mean(a+b)"]
    assert set(mean_rows["fold"]) == {0, 1}
    assert (table[table["model"] == "a"]["roc_auc"] == 1.0).all()
    assert (table[table["model"] == "b"]["roc_auc"] == 0.75).all()   # 3 of the 4 positive-negative pairs in order
    assert (mean_rows["roc_auc"] == 1.0).all()                       # mean = .35 .65 .2 .8 per fold: perfectly ordered


def test_read_oof_refuses_mismatched_folds(tmp_path):
    from mirtar.site_check import read_oof
    ids = ["train_0", "train_1", "train_2", "train_3"]
    pd.DataFrame({"sample_id": ids, "probability": [.1, .9, .2, .8], "fold": [0, 0, 1, 1]}).to_csv(tmp_path / "a.csv", index=False)
    pd.DataFrame({"sample_id": ids, "probability": [.2, .8, .3, .7], "fold": [0, 1, 0, 1]}).to_csv(tmp_path / "b.csv", index=False)
    pd.DataFrame({"sample_id": ids, "probability": [.2, .8, .3, .7]}).to_csv(tmp_path / "c.csv", index=False)
    probabilities, folds = read_oof({"a": tmp_path / "a.csv"}, ids)
    assert list(folds) == [0, 0, 1, 1]
    with pytest.raises(ValueError, match="other folds"):
        read_oof({"a": tmp_path / "a.csv", "b": tmp_path / "b.csv"}, ids)
    with pytest.raises(ValueError, match="fold column"):
        read_oof({"c": tmp_path / "c.csv"}, ids)


def test_site_bootstrap_intervals_are_wider_over_sites_when_sites_repeat():
    from mirtar.site_check import site_bootstrap_table
    rng = np.random.default_rng(0)
    base = ["".join(rng.choice(list("ACGT"), 50)) for _ in range(20)]
    # 20 sites, 10 identical rows each (same label, same score): really only 20 independent rows
    sites = pd.Series([base[i // 10] for i in range(200)])
    site_label = np.arange(20) % 2
    site_score = site_label * 0.6 + rng.uniform(0, 1, 20)
    labels = pd.Series(np.repeat(site_label, 10))
    scores = pd.Series(np.repeat(site_score, 10) / 1.6)
    table = site_bootstrap_table({"m": scores}, labels, sites, repeats=300).iloc[0]
    assert table["ci_sites_low"] <= table["roc_auc"] <= table["ci_sites_high"]
    assert (table["ci_sites_high"] - table["ci_sites_low"]) > (table["ci_rows_high"] - table["ci_rows_low"])
    assert table["site_groups"] == 20
