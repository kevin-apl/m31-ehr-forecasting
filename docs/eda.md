# EDA findings

Produced by `scripts/eda.py` on the raw release. Counts are train/val unless stated.

## Splits

- 2,791 train, 365 val, 358 test patients. Every table contains only patients of its own split.
- Every test patient has an anchor in `test_anchors.csv`.

## How the test set was truncated (and how train/val must be prepared to match)

1. **By calendar date, strictly before the anchor.** No test event, start or stop, falls on or
   after the anchor date. Train/val anchors are therefore the last encounter minus five years,
   floored to the date; history is events with time `< anchor_date`, and anything on the anchor
   day belongs to the future.
2. **Spanning records are kept with STOP blanked.** The share of test rows with a blank STOP
   matches train/val after blanking every STOP on or after the anchor (medications 0.044 vs 0.036,
   conditions 0.730 vs 0.731, careplans 0.667 vs 0.657). Train/val rule: keep rows with
   `START < anchor`, set `STOP` to missing when `STOP >= anchor`.
3. **`DEATHDATE` is blank for every test patient.** In train/val, 1,354 of 3,156 patients (43%)
   died, always 0 to 15 days after their last encounter, so `DEATHDATE` encodes the anchor and the
   outcome window. Drop it.
4. **`HEALTHCARE_EXPENSES` and `HEALTHCARE_COVERAGE` include the withheld future, in test too.**
   The task ReadMe does not mention them; the Synthea data dictionary defines them as "total
   lifetime" costs. Expenses grow with years lived (r = 0.49 in train/val). Fitting that curve on
   train/val and reading it at each test patient's age explains the test values when the age is
   taken at anchor + 5 years (median log-residual -0.001 for the 48 test patients under 30, where
   the five years matter most) but not at the anchor (+0.183). So the organisers did not recompute
   them at truncation, and they carry post-anchor spending in every split. Drop both.
5. **Imaging leakage is only handled for test.** The organisers excluded 5 post-anchor test
   studies; 45 of 265 train/val DICOM files are dated on or after the anchor and must be filtered
   by us. Genomics is static germline data (322 variants per file, about a quarter of patients)
   with no time axis.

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
