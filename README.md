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

## Models

Tabular baselines (prevalence, age+sex, logistic regression, gradient boosting) on per-patient counts:

```bash
uv run python scripts/baseline.py       # writes outputs/baseline/
uv run python scripts/baseline.py --no-year   # without the anchor_year column -> *_noyear.csv
```

Decoder-only transformer, pretrained to predict the next event and fine-tuned for the 40 targets:

```bash
uv run python scripts/train_transformer.py prepare                   # tokenize -> data/processed/timelines/
uv run python scripts/train_transformer.py pretrain                  # -> checkpoints/pretrain.pt; --seed k -> pretrain_sk.pt
uv run python scripts/train_transformer.py finetune --init pretrained  # or --init scratch; --no-year; --pretrain-seed k
```

One token per event (`table:code`), a decile token after each numeric lab, a log-scale gap token at
each new day, and an age embedding on every token. Each input starts with demographics and the
distinct conditions diagnosed before its window, and fine-tuning inputs end with an `[ANCHOR]` token
whose hidden state feeds a 40-way sigmoid head. Pretraining uses the full timelines of train
patients only; 10% of train is held out as a dev set for early stopping in both stages, so val is
only scored, as in the baseline. The code picks CUDA, MPS or CPU automatically. Runs log to wandb
offline by default (`outputs/wandb/`); pass `--wandb online` after `wandb login`, or upload with
`bash scripts/sync_wandb.sh`, which logs in if needed and skips runs already uploaded. Each fine-tuning run writes val metrics and val/test predictions to
`outputs/transformer/<run>/`; `predictions_test.csv` is in the submission format.

Fine-tuning options: `--select map` early-stops on dev mAP instead of dev loss; `--body-lr-scale 0.1`
lowers the learning rate of everything but the classifier head; `--freeze-layers N` freezes the first N
blocks; `--lm-weight w` keeps a next-event loss on the fine-tuning inputs; `--train-prior` keeps conditions
already diagnosed before the anchor in the training loss (their predictions are still set to 0). Extra training anchors, 1 to 3
years before each fit patient's own (val and test are still scored only at the official anchor), are a
separate data package:

```bash
uv run python scripts/prepare_multianchor.py     # -> data/processed/timelines_multianchor/
uv run python scripts/train_transformer.py finetune --init pretrained --data timelines_multianchor
```

Genomics is kept out of the main models because carrying a pathogenic variant encodes stroke (see
`docs/genomics.md`). To try it anyway, a separate package adds a `gene:<GENE>` token per gene a patient carries a
pathogenic variant in, to every split, and the baseline gets matching 0/1 columns:

```bash
uv run python scripts/prepare_genomics.py        # -> data/processed/timelines_genomics/
uv run python scripts/train_transformer.py finetune --init pretrained --data timelines_genomics
uv run python scripts/baseline.py --genomics     # -> outputs/baseline/*_genomics.csv
```

To compare models on val, with paired-bootstrap differences against the first one (`a+b` averages runs;
`--exclude 230690007` leaves stroke out of the metrics):

```bash
uv run python scripts/compare_models.py transformer/pretrained_s0 transformer/scratch_s0 baseline:gbm
```

## Layout

```
src/ehrfc/    # package code
notebooks/    # exploratory analysis
scripts/      # pipeline entry points
data/         # raw and processed data (untracked)
```
