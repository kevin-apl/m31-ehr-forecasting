"""Data locations. Override the raw data root with the EHRFC_DATA_DIR environment variable."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("EHRFC_DATA_DIR", REPO_ROOT / "data" / "raw"))
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
SPLITS_DIR = REPO_ROOT / "data" / "splits"

TRAIN_VAL_DIR = DATA_DIR / "train_val"
TEST_DIR = DATA_DIR / "test"
GENOMICS_DIR = DATA_DIR / "genomics"
IMAGING_DIR = DATA_DIR / "imaging"

PATIENT_SPLITS = DATA_DIR / "patient_splits.csv"
TARGET_CONDITIONS = DATA_DIR / "target_conditions.csv"
TEST_ANCHORS = DATA_DIR / "test_anchors.csv"
