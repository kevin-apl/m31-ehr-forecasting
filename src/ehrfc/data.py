"""Loaders for the raw Synthea tables, with all date columns parsed to tz-naive UTC timestamps."""

from pathlib import Path

import pandas as pd

from ehrfc import paths

TABLES = [
    "allergies",
    "careplans",
    "conditions",
    "devices",
    "encounters",
    "imaging_studies",
    "immunizations",
    "medications",
    "observations",
    "patients",
    "procedures",
]

DATE_COLUMNS = {"START", "STOP", "DATE", "BIRTHDATE", "DEATHDATE"}

# Codes are identifiers, not numbers (SNOMED, RxNorm, LOINC, CVX); keep them as strings.
STRING_COLUMNS = {"CODE", "REASONCODE", "BODYSITE_CODE", "MODALITY_CODE", "SOP_CODE", "VALUE", "ZIP"}


def _split_dir(split: str) -> Path:
    if split == "train_val":
        return paths.TRAIN_VAL_DIR
    if split == "test":
        return paths.TEST_DIR
    raise ValueError(f"split must be 'train_val' or 'test', got {split!r}")


def load_table(name: str, split: str) -> pd.DataFrame:
    """Load one table for 'train_val' or 'test'."""
    path = _split_dir(split) / f"{name}.csv"
    header = pd.read_csv(path, nrows=0).columns
    dtype = {c: "string" for c in header if c in STRING_COLUMNS}
    df = pd.read_csv(path, dtype=dtype)
    for col in DATE_COLUMNS.intersection(df.columns):
        df[col] = pd.to_datetime(df[col], utc=True, format="ISO8601").dt.tz_localize(None)
    return df


def load_splits() -> pd.DataFrame:
    return pd.read_csv(paths.PATIENT_SPLITS)


def load_targets() -> pd.DataFrame:
    return pd.read_csv(paths.TARGET_CONDITIONS, dtype={"CODE": "string"})


def load_test_anchors() -> pd.DataFrame:
    return pd.read_csv(paths.TEST_ANCHORS, parse_dates=["anchor_date"])


def last_encounter(encounters: pd.DataFrame) -> pd.Series:
    """Per-patient last encounter time: latest STOP, falling back to START where STOP is blank."""
    end = encounters["STOP"].fillna(encounters["START"])
    return end.groupby(encounters["PATIENT"]).max()


def compute_anchors(encounters: pd.DataFrame) -> pd.Series:
    """Anchor = last encounter minus five calendar years (per the task ReadMe)."""
    return last_encounter(encounters) - pd.DateOffset(years=5)
