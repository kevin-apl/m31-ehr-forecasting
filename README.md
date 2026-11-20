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

## Layout

```
src/ehrfc/    # package code
notebooks/    # exploratory analysis
scripts/      # pipeline entry points
data/         # raw and processed data (untracked)
```
