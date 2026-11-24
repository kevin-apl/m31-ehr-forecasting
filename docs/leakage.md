# Leakage audit

Which fields carry information from on or after the anchor, how we know, and how the pipeline
handles each one. Evidence comes from `scripts/eda.py` (truncation rules), `scripts/plot_costs.py`
(cost-versus-age plot) and `scripts/cost_leakage.py` (everything about costs and dispenses).

## Summary

| Field | Leaks in train/val | Leaks in test | Handling |
|---|---|---|---|
| Events on or after the anchor date | yes | no (removed) | cut history at `< anchor_date` |
| `STOP` on or after the anchor | yes | no (blanked) | blank it, as the test release does |
| `patients.DEATHDATE` | yes | no (blanked) | drop |
| `patients.HEALTHCARE_EXPENSES` | yes | **yes** | drop |
| `patients.HEALTHCARE_COVERAGE` | yes | **yes**, encodes lung cancer and stroke | drop |
| `medications.DISPENSES`, `TOTALCOST` on rows spanning the anchor | yes | **yes** | drop both columns |
| Train/val DICOM files dated on or after the anchor | yes | no (removed) | filter by study date |
| Genomics: having a file, and carrying a pathogenic variant | yes, encodes stroke | **yes**, encodes stroke | leave out |

"Leaks in test" means the organisers' truncation did not remove the future from that field, so a
model using it would score well on the hidden labels for the wrong reason.

## How the test release was truncated

Train/val has to be prepared the same way, or the model trains on a different input distribution
from the one it is scored on.

- **By calendar date, strictly before the anchor.** No test event, start or stop, falls on or after
  the anchor date. Train/val anchors are the last encounter minus five years, floored to the date;
  events on the anchor day count as future.
- **Rows spanning the anchor are kept, with `STOP` blanked.** The share of test rows with a blank
  `STOP` matches train/val after blanking every `STOP` on or after the anchor (medications 0.044 vs
  0.036, conditions 0.730 vs 0.731, careplans 0.667 vs 0.657).

## `DEATHDATE`

Blank for every test patient. In train/val, 1,354 of 3,156 patients (43%) died, always 0 to 15 days
after their last encounter, so `DEATHDATE` gives away both the anchor and the end of the outcome
window.

## `HEALTHCARE_EXPENSES` and `HEALTHCARE_COVERAGE`

### What they are

The Synthea data dictionary defines `HEALTHCARE_EXPENSES` as "the total lifetime cost of healthcare
to the patient (i.e. what the patient paid)" and `HEALTHCARE_COVERAGE` as "the total lifetime cost
of healthcare services that were covered by Payers (i.e. what the insurance company paid)". They
are complements, not a total and its covered share.

What "the patient paid" includes depends on the Synthea version. Current master exports
out-of-pocket costs only, excluding premiums. Releases v2.6.1 and v2.7.0 (2020 to 2021, when this
dataset was generated) export `Person.getHealthcareExpenses()`, which sums a monthly insurance
premium plus copays and uncovered claim costs. This data matches the older definition: the median
patient has $1.35M of expenses against about $26k of out-of-pocket costs on their encounter and
medication rows, and expenses accrue at a steady ~$20k per year of life. Expenses are therefore
mostly premiums, which accrue whether or not care is used.

### Neither total was recomputed at the anchor

- **Expenses.** Fitting expenses against years lived on train/val, then reading that curve at each
  test patient's age, explains the test values at age at anchor + 5 years (median log-residual
  -0.001 for the 48 test patients under 30, where five years matter most) but not at the anchor
  (+0.183). See `outputs/eda/healthcare_costs.png`.
- **Coverage.** An exact rebuild from the rows is not possible: the export leaves out some claim
  detail, for example line-item payer shares and plan adjustments. A non-negative least-squares fit
  of coverage on per-patient row costs (encounter and medication payer coverage carry the weight)
  reproduces train/val coverage with a median ratio of 1.25. Applied to the rows each split
  releases:

  | Coverage ÷ prediction from visible rows | Median | IQR |
  |---|---|---|
  | Train/val, full record | 1.25 | 0.91 to 1.96 |
  | Train/val, rows cut at anchor, total untouched | 2.55 | 1.42 to 4.79 |
  | Test | 2.56 | 1.48 to 4.73 |

  Test coverage matches the "total untouched" simulation, not the recomputed one.

### Coverage carries the labels

Gradient boosting with 5-fold CV on train+val, leak-free anchor features (age, sex, pre-anchor claim
cost and encounter counts) with and without each total:

| | Leak-free | + expenses | + coverage |
|---|---|---|---|
| Macro AUROC (37 targets with >= 20 positives) | 0.695 | 0.696 | 0.712 |
| Macro mAP | 0.104 | 0.107 | 0.158 |

The gain is concentrated in lung cancer (non-small cell lung cancer AP 0.09 to 0.68) and stroke (AP
0.11 to 0.26). Of 177 train/val patients with coverage above $100k, 61 are diagnosed with lung
cancer after the anchor, against 34 of the other 2,979. Expenses add almost nothing because
premiums dominate them; insurers pay most of an expensive treatment, so its cost lands in coverage.

### Leakage, not confounding

A sicker patient could have both higher coverage and more future disease without any leak. Two
checks rule that out for the large effects:

1. **Rich pre-anchor history first.** With all 453 pre-anchor features (every condition, medication
   and procedure code, smoking status, age, sex, encounter counts), adding pre-anchor payer dollars
   changes nothing, while post-anchor payer dollars reproduce and exceed the coverage gain:

   | AP (AUROC) | Rich history | + coverage | + payer $ before anchor | + payer $ after anchor |
   |---|---|---|---|---|
   | Non-small cell lung cancer | 0.21 (0.88) | 0.77 (0.96) | 0.20 (0.88) | 0.82 (0.97) |
   | Suspected lung cancer | 0.21 (0.90) | 0.79 (0.96) | 0.19 (0.89) | 0.81 (0.97) |
   | Stroke | 0.17 (0.77) | 0.44 (0.87) | 0.17 (0.77) | 0.77 (0.95) |
   | Heart failure | 0.25 (0.80) | 0.28 (0.81) | 0.25 (0.80) | 0.36 (0.83) |
   | Myocardial infarction | 0.42 (0.86) | 0.44 (0.87) | 0.43 (0.87) | 0.42 (0.87) |

2. **Timing.** Patients diagnosed with lung cancer after the anchor have 97% of their payer dollars
   after it (median $170k), and the same pre-anchor payer spending as everyone else (median $1,556
   vs $1,570).

Confounding is plausible for gradual conditions such as heart failure and myocardial infarction, but
there coverage adds little.

## Medication `DISPENSES` and `TOTALCOST`

`TOTALCOST` equals `BASE_COST × DISPENSES` on every row. Each drug is dispensed at its own fixed
rate: measured on train/val rows with a real `START` and `STOP` (at least two months long), most
drugs run at about one dispense per month and a few at about one per day (lisinopril and amlodipine,
30.44 per month). Within a drug the rate barely varies: the 90th/10th percentile ratio is at most
1.2 for 87% of the 53 drugs with 20 or more rows (median 1.06).

Dividing each row's `DISPENSES` by its drug's rate times the months elapsed gives about 1 when
nothing after the anchor is counted:

| `DISPENSES` ÷ (drug rate × months elapsed) | Rows with a known drug rate | Median | Share > 1.5 |
|---|---|---|---|
| Train/val rows ending before the anchor, months to own `STOP` | 228,336 | 1.00 | 0.00 |
| Test closed rows, months to own `STOP` | 22,008 | 1.00 | 0.00 |
| Train/val rows spanning the anchor, months to the anchor | 6,075 | 2.12 | 0.63 |
| Train/val never-stopped rows, months to the anchor | 640 | 1.24 | 0.28 |
| **Test `STOP`-blank rows, months to the anchor** | **781** | **2.13** | **0.61** |

The two reference rows confirm the per-drug rate predicts counts exactly when the whole prescription
is visible. Test `STOP`-blank rows match the train/val spanning rows, not 1. Example: a test
patient's methotrexate 2.5 mg row started 2015-03-04, 16 months before the anchor, with `STOP`
blanked and 41 dispenses. Methotrexate runs at 1.01 per month in train/val (3 rows, all identical),
so about 25 of those dispenses fell after the anchor. Rows whose drug never has a closed train/val
row (268 of 1,049 test rows) have no reference rate and are left out of the table. So these
columns tell a model roughly how many months a test patient kept taking a drug after the anchor.

`scripts/plot_medication_dispenses.py` draws the rate per row for the 20 drugs with the most test
`STOP`-blank rows (685 of 889 such rows covering at least a month), in four groups: train, val,
test rows with a `STOP`, and test rows whose `STOP` was blanked (`outputs/eda/medication_dispenses.png`).
Train, val and test rows with a `STOP` sit tightly at each drug's rate. Test `STOP`-blank rows have
medians about 2 to 2.6 times the rate for most drugs (lisinopril, dispensed daily, 64.5 per month
against 30.44) and about 1.15 to 1.6 times for drugs that never stop: every train/val row of
calcium carbonate, alendronic acid, leuprolide, docetaxel, vitamin B12 and ferrous sulfate has a
blank `STOP`, so their dispenses run to the end of the record, five years past the anchor, and the
smaller ratio reflects rows that mostly started long before it.

One exception runs the other way: simvastatin 10 mg (code 314231), whose test `STOP`-blank median is
0.22 per month. Every train/val row of this drug has exactly 12 dispenses (17,548 rows) or 10 (738),
whatever its length; a typical row is a one-year prescription at 1.00 per month, and the rare rows
lasting years or decades give rates near 0.02. The test `STOP`-blank rows mix both: 74 with a window
of at most 12 months to the anchor (median 1.65, leaking like other drugs) and 83 longer ones
(median 0.05). Long rows make up 53% of them against 4% of train/val rows with a `STOP`, presumably
because a row lasting decades is far more likely to span the anchor.

The cause is in Synthea's medication export (`CSVExporter.medication`, identical in v2.6.1 and
v2.7.0). If the prescribing module sets `refills`, `DISPENSES` is that number regardless of how long
the drug was active. Otherwise it is the active time divided by the dispense period (one month by
default), with active time running to the real `STOP`, or to the end of the simulation when there is
none, which is why spanning rows count post-anchor dispenses. Simvastatin 10 mg comes from the
`veteran_hyperlipidemia` module, whose initial order has `"refills": 10` and yearly renewal
`"refills": 12`. In the data every train/val row of it has reason hyperlipidemia, comes from a
follow-up encounter and has 10 (initial orders, 710 of 738 longer than 13 months) or 12 (renewals,
nearly all about a year) dispenses. Fixed-refill counts carry no post-anchor information; the short
renewal rows that span the anchor still do (12 dispenses over a few months implies the prescription
continued). Simvastatin 20 mg has no recorded reason, comes mostly from check-ups and has 1 to 195
dispenses scaling with row length, like other time-based drugs. Not checked: whether any other
Synthea module prescribes code 314231, and which exact Synthea version generated this dataset.
Survival is not the issue, since every record runs to five years after its anchor by construction;
the leak is how long each treatment continued. Its effect on the labels has not been measured. Both
columns are dropped.

### Possible Synthea export error behind simvastatin 10 mg

The prescription itself is clinically sensible: one tablet daily, 30-day supplies, 10 refills on the
initial order and 12 on each yearly renewal. The export's handling of it looks wrong:

- **Dispenses ignore how long the order was active.** With `refills` set, `DISPENSES` is the refill
  count. 710 of 738 initial orders here run longer than 13 months, some for decades, yet still record
  10 dispenses; a daily statin over 30 years would need about 360 fills. A renewal stopped after a
  few months still records 12.
- **Off by one against its own comment.** The code says `// dispenses = refills + original` but
  returns `refills` alone, so 10 refills give 10 dispenses instead of 11.
- **Costs inherit it.** `TOTALCOST` is `BASE_COST × DISPENSES`, so long rows are under-costed. Base
  cost is also $0.02 to $0.03 per dispense with zero payer coverage on every row, implausibly cheap
  for a 30-day supply.
- **`DISPENSES` means different things for different drugs:** active time for time-based drugs, a
  fixed number for fixed-refill drugs, with nothing in the row to say which.

Based on code excerpts from `CSVExporter.medication` at v2.6.1 and v2.7.0 and the
`veteran_hyperlipidemia` module at v2.7.0, not a full read of the repository. Why initial orders stay
active for decades depends on the module's state transitions, which have not been verified. For this
project it is one more reason not to use `DISPENSES` or `TOTALCOST`; `START`, `STOP` and the drug
code remain usable.

## Imaging and genomics

- The organisers excluded 5 test DICOM studies dated on or after the anchor
  (`imaging/manifest.csv`, `leak_safe = no`) but left train/val whole: 45 of 265 train/val files are
  dated on or after the anchor and must be filtered by us.
- Genomics is static germline data (322 variants per file) with no time axis, so it cannot leak the
  window through dates. It leaks through who has it and what they carry: every carrier of a
  pathogenic variant in any of the 6 carried genes has a stroke by the end of the record, and 78% of
  patients with genomics have one against 2.6% without. The pattern holds in the test release
  (`scripts/eda_genomics.py`, [genomics.md](genomics.md)). Genomics is left out of the models.

## For the report

Catching these is part of what the task assesses. Coverage is the one that matters most: a model
that used it would look strong on lung cancer and stroke in the test set too, because the leak
survives into the test inputs.
