"""Tests for the baseline features and metrics: toy-table unit tests, then checks on data/splits."""

import numpy as np
import pandas as pd
import pytest

from ehrfc import data, features, metrics, paths

T = pd.Timestamp


def test_per_condition_skips_single_class_columns():
    y = pd.DataFrame({"a": [0, 1, 0, 1], "b": [0, 0, 0, 0]})
    s = pd.DataFrame({"a": [0.1, 0.9, 0.2, 0.8], "b": [0.5, 0.5, 0.5, 0.5]})
    m = metrics.per_condition(y, s)
    assert m.index.tolist() == ["a"]
    assert m.loc["a", "auroc"] == 1.0 and m.loc["a", "ap"] == 1.0


def test_prior_diagnoses_flags_only_history_codes():
    tables = {"conditions": pd.DataFrame({"PATIENT": ["p1", "p1"], "CODE": ["X", "Z"]})}
    anchors = pd.Series({"p1": T("2020-01-01"), "p2": T("2020-01-01")})
    prior = features.prior_diagnoses(tables, anchors, ["X", "Y"])
    assert prior.loc["p1"].tolist() == [True, False]
    assert prior.loc["p2"].tolist() == [False, False]


built = pytest.mark.skipif(not (paths.SPLITS_DIR / "test" / "patients.parquet").exists(),
                           reason="run scripts/build_splits.py first")


@pytest.fixture(scope="module")
def feats():
    loaded = {s: features.load_split(s) for s in ("train", "val", "test")}
    vocab = features.fit_vocab(loaded["train"][0])
    return vocab, {s: features.build_features(t, a, vocab) for s, (t, a) in loaded.items()}


@built
def test_same_columns_in_every_split_and_one_row_per_patient(feats):
    _, X = feats
    assert X["train"].columns.equals(X["val"].columns) and X["train"].columns.equals(X["test"].columns)
    for s, Xs in X.items():
        assert Xs.index.is_unique
        assert set(Xs.index) == set(pd.read_csv(paths.SPLITS_DIR / s / "anchors.csv")["Id"])


@built
def test_vocab_comes_from_train_only(feats):
    vocab, _ = feats
    train_codes = set(pd.read_parquet(paths.SPLITS_DIR / "train" / "conditions.parquet")["CODE"])
    assert set(vocab.codes["conditions"]) <= train_codes


@built
def test_missing_values_only_where_documented(feats):
    _, X = feats
    nan_cols = X["train"].columns[X["train"].isna().any()]
    assert all(c.startswith(("cond_years_since:", "obs_latest:")) for c in nan_cols), list(nan_cols)
    assert np.isfinite(X["train"].drop(columns=nan_cols).to_numpy()).all()


@built
def test_no_label_positive_where_prior_diagnosis():
    codes = data.load_targets()["CODE"].tolist()
    for s in ("train", "val"):
        tables, anchors = features.load_split(s)
        prior = features.prior_diagnoses(tables, anchors, codes)
        labels = features.load_labels(s).loc[anchors.index, codes]
        assert not (labels.to_numpy().astype(bool) & prior.to_numpy()).any()


def test_paired_bootstrap_is_zero_against_itself_and_signed_against_a_worse_model():
    rng = np.random.default_rng(0)
    y = pd.DataFrame(rng.integers(0, 2, (200, 3)), columns=list("abc"))
    good = y + rng.normal(0, 0.5, y.shape)
    bad = pd.DataFrame(rng.normal(0, 1, y.shape), columns=y.columns)
    d = metrics.paired_bootstrap(y, {"good": good, "same": good.copy(), "bad": bad}, reference="good", n=50)
    assert np.allclose(d.loc["same"], 0)
    assert d.loc["bad", "d_auroc_lo"] > 0 and d.loc["bad", "d_map_lo"] > 0
