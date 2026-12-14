"""The prediction path that the final test depends on: several models averaged, answers file, row selection."""
import pickle
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mirtar import predict as predict_script
from mirtar.models import build_model
from mirtar.testing import synthetic_pairs

ROOT = Path(__file__).resolve().parents[1]


def write_tsv(path, table):
    table.rename(columns={"mirna": "noncodingRNA", "target": "gene"})[["noncodingRNA", "gene", "label"]].to_csv(
        path, sep="\t", index=False)


@pytest.fixture
def setup(tmp_path):
    table = synthetic_pairs(80)
    write_tsv(tmp_path / "pairs.tsv", table)
    models = []
    for name in ("seed_rule", "kmer_logistic"):
        model = build_model(name, seed=0).fit(table)
        with open(tmp_path / f"{name}.pkl", "wb") as handle:
            pickle.dump(model, handle)
        models.append((tmp_path / f"{name}.pkl", model))
    return table, models, tmp_path


def test_several_models_are_averaged_and_answers_are_written(setup):
    table, models, tmp = setup
    predict_script.main(["--model", *[str(p) for p, _ in models], "--data", str(tmp / "pairs.tsv"), "--prefix", "pairs",
                         "--out", str(tmp / "p.csv"), "--answers-out", str(tmp / "a.csv")])
    predictions, answers = pd.read_csv(tmp / "p.csv"), pd.read_csv(tmp / "a.csv")
    expected = np.mean([model.predict_proba(table) for _, model in models], axis=0)
    assert list(predictions["sample_id"]) == [f"pairs_{i}" for i in range(80)]
    assert np.allclose(predictions["probability"], expected)
    assert list(answers["label"]) == list(table["label"]) and list(answers["sample_id"]) == list(predictions["sample_id"])


def test_only_the_listed_rows_are_predicted(setup):
    table, models, tmp = setup
    pd.DataFrame({"sample_id": ["pairs_3", "pairs_10"]}).to_csv(tmp / "ids.csv", index=False)
    predict_script.main(["--model", str(models[0][0]), "--data", str(tmp / "pairs.tsv"), "--prefix", "pairs",
                         "--only-ids", str(tmp / "ids.csv"), "--out", str(tmp / "p.csv")])
    assert list(pd.read_csv(tmp / "p.csv")["sample_id"]) == ["pairs_3", "pairs_10"]


def test_duplicated_pairs_do_not_abort_prediction(setup):
    table, models, tmp = setup
    write_tsv(tmp / "dup.tsv", pd.concat([table, table.iloc[:3]], ignore_index=True))
    predict_script.main(["--model", str(models[0][0]), "--data", str(tmp / "dup.tsv"), "--prefix", "pairs", "--out", str(tmp / "p.csv")])
    assert len(pd.read_csv(tmp / "p.csv")) == 83


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def test_the_official_test_prefix_needs_an_explicit_flag(setup):
    table, models, tmp = setup
    args = ["--model", str(models[0][0]), "--data", str(tmp / "pairs.tsv"), "--prefix", "test", "--out", str(tmp / "p.csv")]
    with pytest.raises(SystemExit):
        predict_script.main(args)
    assert not (tmp / "p.csv").exists()
    predict_script.main(args + ["--allow-test"])
    assert (tmp / "p.csv").exists()


def test_final_test_script_refuses_without_the_flag_and_without_frozen_models():
    script = "scripts/final_test.sh"  # relative: bash on Windows mangles backslashes
    assert subprocess.run(["bash", script], cwd=ROOT, capture_output=True).returncode == 1
    result = subprocess.run(["bash", script, "--i-know-this-is-the-single-final-run", "nothing.tsv.gz"], cwd=ROOT, capture_output=True)
    assert result.returncode == 1 and not (ROOT / "results" / "test").exists()
