# Forecasting Future Conditions from Patient Timelines

Predicts which of 40 target conditions are newly diagnosed in the five years after each
patient's anchor date, from synthetic (Synthea) EHR timelines.

## Setup

```bash
uv sync
```

## Data

The dataset is not tracked in git. Place the provided release at `data/raw/` so that it
contains `patient_splits.csv`, `target_conditions.csv`, `test_anchors.csv`, `train_val/`,
`test/`, `genomics/` and `imaging/`. To keep it elsewhere, set `EHRFC_DATA_DIR` to its path.

Then build the leak-free splits:

```bash
uv run python scripts/build_splits.py   # writes data/splits/{train,val,test}/
uv run pytest                           # checks the rules and the built output
```

Each split folder uses the organisers' patient assignment from `patient_splits.csv`. Train and val
are cut at each patient's anchor the same way the test release was (see `docs/leakage.md`), and the
fields that leak the outcome window are dropped from all three splits, so they share one schema.
Each folder holds one parquet file per table, `anchors.csv`, `imaging_files.csv` (DICOMs dated
before the anchor) and `genomics_files.csv`; train and val also get `labels.csv`, with one 0/1
column per target condition code.

## Layout

```
src/ehrfc/    # package code
notebooks/    # exploratory analysis
scripts/      # pipeline entry points
data/         # raw and processed data (untracked)
```
