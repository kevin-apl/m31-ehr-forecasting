"""Tests for the split builder: unit tests on toy tables, then checks on the built data/splits output.

The output checks skip if `scripts/build_splits.py` has not been run.
"""

import pandas as pd
import pytest

from ehrfc import data, paths, splits

T = pd.Timestamp


# --- unit tests on toy tables ---------------------------------------------------------------

def toy_anchors():
    return pd.Series({"p1": T("2020-01-01"), "p2": T("2015-06-01")})


def test_truncate_cuts_strictly_before_anchor_and_blanks_spanning_stop():
    df = pd.DataFrame({
        "PATIENT": ["p1", "p1", "p1", "p1", "p2"],
        "START": [T("2019-01-01"), T("2019-06-01"), T("2020-01-01"), T("2019-12-31 23:00"), T("2016-01-01")],
        "STOP": [T("2019-02-01"), T("2021-01-01"), T("2020-02-01"), pd.NaT, pd.NaT],
        "CODE": list("abcde"),
    })
    out = splits.truncate(df, "conditions", toy_anchors())
    assert out["CODE"].tolist() == ["a", "b", "d"]  # anchor-day row c and post-anchor row e removed
    assert out["STOP"].tolist()[0] == T("2019-02-01")  # closed before the anchor: kept
    assert out["STOP"].isna().tolist() == [False, True, True]  # spanning STOP blanked, blank stays blank


def test_truncate_drops_leaky_columns():
    meds = pd.DataFrame({"PATIENT": ["p1"], "START": [T("2019-01-01")], "STOP": [pd.NaT],
                         "DISPENSES": [3], "TOTALCOST": [9.0], "PAYER_COVERAGE": [1.0]})
    assert set(splits.truncate(meds, "medications", toy_anchors()).columns) == {"PATIENT", "START", "STOP", "PAYER_COVERAGE"}
    pts = pd.DataFrame({"Id": ["p1"], "DEATHDATE": [T("2025-01-01")], "HEALTHCARE_EXPENSES": [1.0],
                        "HEALTHCARE_COVERAGE": [2.0], "GENDER": ["F"]})
    assert splits.truncate(pts, "patients", toy_anchors()).columns.tolist() == ["Id", "GENDER"]


def test_truncate_rejects_patients_without_anchor():
    df = pd.DataFrame({"PATIENT": ["p3"], "DATE": [T("2000-01-01")]})
    with pytest.raises(ValueError):
        splits.truncate(df, "observations", toy_anchors())


def test_labels_count_first_ever_diagnosis_on_or_after_anchor():
    cond = pd.DataFrame({
        "PATIENT": ["p1", "p1", "p1", "p2", "p2"],
        "CODE": ["X", "X", "Y", "X", "Z"],
        # p1: X first seen before the anchor (recurs after) -> 0; Y first on the anchor day -> 1.
        # p2: X first after the anchor -> 1; Z is not a target.
        "START": [T("2018-01-01"), T("2021-01-01"), T("2020-01-01"), T("2016-01-01"), T("2016-01-01")],
    })
    labels = splits.build_labels(cond, toy_anchors(), ["X", "Y"])
    assert labels.loc["p1"].tolist() == [0, 1]
    assert labels.loc["p2"].tolist() == [1, 0]
    assert labels.columns.tolist() == ["X", "Y"]


def test_train_val_anchor_is_last_encounter_minus_five_years_floored():
    enc = pd.DataFrame({"PATIENT": ["p1", "p1"], "START": [T("2020-03-01 10:00"), T("2024-07-15 09:00")],
                        "STOP": [T("2020-03-01 11:00"), pd.NaT]})
    assert splits.train_val_anchors(enc)["p1"] == T("2019-07-15")


# --- checks on the built output -------------------------------------------------------------

built = pytest.mark.skipif(not (paths.SPLITS_DIR / "test" / "patients.parquet").exists(),
                           reason="run scripts/build_splits.py first")


def read(split, name, columns=None):
    return pd.read_parquet(paths.SPLITS_DIR / split / f"{name}.parquet", columns=columns)


def anchors(split):
    return pd.read_csv(paths.SPLITS_DIR / split / "anchors.csv", parse_dates=["anchor_date"]).set_index("Id")["anchor_date"]


@built
@pytest.mark.parametrize("split", splits.SPLITS)
def test_patients_match_official_assignment(split):
    assignment = data.load_splits()
    expected = set(assignment.loc[assignment["split"] == split, "Id"])
    assert set(read(split, "patients", ["Id"])["Id"]) == expected
    assert set(anchors(split).index) == expected
    for name in splits.EVENT_DATE:
        assert set(read(split, name, ["PATIENT"])["PATIENT"]) <= expected


@built
@pytest.mark.parametrize("split", splits.SPLITS)
def test_no_date_on_or_after_anchor(split):
    anc = anchors(split)
    for name, col in splits.EVENT_DATE.items():
        df = read(split, name)
        a = df["PATIENT"].map(anc)
        for c in (col, "STOP"):
            if c in df:
                assert not (df[c] >= a).any(), f"{split}/{name}.{c} has dates on/after the anchor"


@built
def test_same_schema_and_no_leaky_columns_across_splits():
    for name in data.TABLES:
        cols = [read(s, name).columns.tolist() for s in splits.SPLITS]
        assert cols[0] == cols[1] == cols[2], name
        assert not set(cols[0]) & set(splits.LEAKY_COLUMNS.get(name, [])), name


@built
@pytest.mark.parametrize("name", ["conditions", "careplans", "medications", "encounters"])
def test_blank_stop_share_matches_test(name):
    # Test was truncated by the organisers; train/val by us. If the rules match, blank-STOP shares should too.
    share = {s: read(s, name, ["STOP"])["STOP"].isna().mean() for s in splits.SPLITS}
    assert abs(share["train"] - share["test"]) < 0.03, share
    assert abs(share["val"] - share["test"]) < 0.05, share


@built
@pytest.mark.parametrize("split", ["train", "val"])
def test_labels_shape_and_no_positive_for_prior_diagnosis(split):
    codes = data.load_targets()["CODE"].tolist()
    labels = pd.read_csv(paths.SPLITS_DIR / split / "labels.csv", index_col="patient_id")
    assert labels.columns.tolist() == codes
    assert set(labels.index) == set(anchors(split).index)
    assert set(labels.stack().unique()) <= {0, 1}
    prior = read(split, "conditions", ["PATIENT", "CODE"])
    prior = prior[prior["CODE"].isin(codes)].drop_duplicates()
    assert (labels.stack().loc[list(zip(prior["PATIENT"], prior["CODE"]))] == 0).all()


@built
def test_test_split_has_no_labels_and_untouched_rows():
    assert not (paths.SPLITS_DIR / "test" / "labels.csv").exists()
    for name in data.TABLES:
        assert len(read("test", name)) == len(data.load_table(name, "test")), name


@built
@pytest.mark.parametrize("split", splits.SPLITS)
def test_imaging_files_dated_before_anchor_and_exist(split):
    im = pd.read_csv(paths.SPLITS_DIR / split / "imaging_files.csv", parse_dates=["study_date"])
    assert (im["study_date"] < im["patient_id"].map(anchors(split))).all()
    assert all((paths.DATA_DIR / p).exists() for p in im["path"])
