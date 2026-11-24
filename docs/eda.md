# EDA findings

Produced by `scripts/eda.py` on the raw release. Counts are train/val unless stated.

## Splits

- 2,791 train, 365 val, 358 test patients. Every table contains only patients of its own split.
- Every test patient has an anchor in `test_anchors.csv`.

## Truncation and leakage

How the test release was truncated, which fields leak the outcome window, and how each is handled
are documented in [leakage.md](leakage.md). In short: cut train/val history at the anchor date,
blank `STOP` values on or after it, drop `DEATHDATE`, `HEALTHCARE_EXPENSES`, `HEALTHCARE_COVERAGE`
and the medication `DISPENSES`/`TOTALCOST` columns, and filter train/val DICOM files by study date.

## Optional modalities

- Imaging: 293 DICOM files, one per patient with imaging (265 train/val, 28 test).
- Genomics: 888 files of 322 germline variants each (713 train, 87 val, 88 test), about a quarter
  of patients. It encodes stroke and is left out of the models; see [genomics.md](genomics.md).

## Labels

- Label = first-ever diagnosis of a target code on or after the anchor. No first diagnosis falls
  after the last encounter, so the window is closed by construction.
- Mean 1.87 new target conditions per patient; 16.5% of patients have none.
- Prevalence ranges from 26.5% (viral sinusitis) to 1.0% (fetus with unknown complication). Many
  conditions have 5 to 15 positives in val, so per-condition val metrics are noisy.
- A prior diagnosis rules out a positive label, and priors are common for some targets (obesity
  1,406 train patients, prediabetes 1,146, viral sinusitis 1,142, anemia 1,084).
- Pneumonia and prostate metastasis never appear before any anchor.
- Near-duplicate labels: abnormal gait and silent micro-hemorrhage of brain are identical
  (r = 1.000); the three lung-cancer codes correlate at 0.94 to 0.99; prostate neoplasm and
  carcinoma in situ at 0.88.

## Inputs

- Age at anchor is similar across splits (median 64 train/val, 63 test; range 0.1 to 105).
- Pre-anchor events per patient: median about 190, 95th percentile about 1,000 (train/val) and
  630 (test), maximum 8,091. Sequences need truncation or compression; observations dominate.
- Vocabulary is small: about 740 codes across tables. 13 test codes never occur in train/val, so
  the tokenizer needs an unknown token.
- Observations: 117 numeric codes (all values parse) and 38 text codes (2,011 distinct values).
  99% of observation rows share an exact timestamp with another row of the same patient, so
  events cluster into encounters and order within a visit is arbitrary.
