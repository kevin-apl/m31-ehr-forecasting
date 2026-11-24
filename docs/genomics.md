# Genomics EDA

Produced by `scripts/eda_genomics.py`; full output in `outputs/eda/genomics_report.txt`. Counts are
train+val (800 patients with genomics) unless stated. "At risk" means no diagnosis of that condition
before the anchor; "ever" means diagnosed before the anchor or newly in the five-year window, i.e. by the
end of the record. Genomics is not used by any model.

## Summary

- The panel is cardiovascular, lipid, clotting and Alzheimer's: 161 variant sites in 104 genes, the
  same for every patient. It has no colorectal cancer or polyposis gene.
- Only 6 genes carry a pathogenic or likely-pathogenic variant in anyone: CCL2, HFE, APOE, F5, F2, LPL.
- Genomics does not help with recurrent rectal polyp: no gene or site is associated with it after
  correcting for multiple tests.
- Genomics is a near-deterministic stroke marker. Every carrier of any of the 6 genes has a stroke by
  the end of the record, and the test release has the same pattern. This looks like an artifact of how
  the data was generated, not biology, so it is treated as a leak (see [leakage.md](leakage.md)).

## Panel

- 888 files (713 train, 87 val, 88 test), one per patient with genomics: about a quarter of patients.
- Each file has 322 rows: 161 sites, each on two chromosome copies (`FS1`, `FS2`). `VARIANT` marks
  whether that copy carries the variant allele, so a patient has 0, 1 or 2 variant alleles per site.
- Sites by `CLINICAL_SIGNIFICANCE`: 79 uncertain, 36 pathogenic, 7 likely pathogenic, 12 benign,
  4 likely benign, 11 risk factor, 6 association, 6 drug response.
- Genes include APOE, LDLR, PCSK9, APOB, LPA, F2, F5, HFE, PSEN1, PSEN2, MYBPC3 and SCN5A. None of APC,
  MLH1, MSH2, MSH6, PMS2, MUTYH, EPCAM, SMAD4, BMPR1A, STK11, POLE or POLD1 is on the panel.

## Pathogenic variants

Carriers of at least one variant allele at a pathogenic or likely-pathogenic site, all 888 patients:

| Gene | Carriers | Share | Homozygous | Pathogenic sites |
|---|---|---|---|---|
| CCL2 | 344 | 38.7% | 120 | 1 |
| HFE | 295 | 33.2% | 113 | 1 |
| APOE | 106 | 11.9% | 38 | 1 |
| F5 | 25 | 2.8% | 12 | 1 |
| F2 | 17 | 1.9% | 2 | 1 |
| LPL | 11 | 1.2% | 4 | 1 |

The other 17 genes with a pathogenic site (37 sites, 16 of them in LDLR) have no carrier. Carried genes
per patient: 0 for 352 patients, 1 for 312, 2 for 189, 3 for 32, 4 for 3.

## Who has genomics

Patients with genomics are not a random quarter:

| | Patients | Mean age at anchor | Male | Ever stroke | Ever MI | Ever CHD | Ever AF |
|---|---|---|---|---|---|---|---|
| With genomics | 800 | 76.6 | 62% | 78.0% | 15.6% | 31.5% | 26.6% |
| Without | 2,356 | 55.8 | 54% | 2.6% | 2.9% | 10.7% | 8.4% |

So having a genomics file at all is itself a strong stroke signal.

## Recurrent rectal polyp

Among patients with genomics, 14 of 740 at risk are newly diagnosed in the window, 74 ever have it and
163 ever have a colon polyp.

- **New recurrent rectal polyp in the window:** no carrier gene is associated (smallest p 0.18, q 0.81).
- **Ever recurrent rectal polyp:** none either (smallest p 0.07, q 0.43). Across all 61 sites that vary,
  tested on allele count, the smallest q is 0.16 (PDE4D, p 0.004).
- **Ever colon polyp:** LPL carriers 6 of 10 against 20% of the rest (p 0.007, q 0.04 over the 6 genes).
  That rests on 10 carriers, and q is corrected only within this one outcome, not across the three
  polyp outcomes and the per-site tests. Treat it as unconfirmed.

Conclusion: the panel has no gene that plausibly drives polyps, and the data shows no association, so
genomics would not help predict recurrent rectal polyp. The signal for it is in the history: prior
polypectomy, colon polyp and colonoscopy.

## Stroke

Across 236 carrier-gene by condition tests (new diagnosis in the window, at-risk patients with
genomics), 6 pass q < 0.05: stroke with CCL2, HFE and APOE, myocardial infarction (lower in HFE and CCL2
carriers), and pneumonia (higher in HFE carriers). The stroke result dominates:

| Carrier of any of the 6 genes | Stroke before anchor | New in window | None by end of record |
|---|---|---|---|
| Yes (484) | 343 | 141 | **0** |
| No (316) | 92 | 48 | 176 |

- **All carriers have a stroke:** each of the 6 genes, taken alone, has 0% of carriers without a stroke
  by the end of the record. Every at-risk carrier gets a stroke in the five-year window.
- **Val:** all 25 at-risk carriers are positive. Setting their stroke probability to 1 would raise
  stroke AP from 0.332 to 0.860 for the 5-seed transformer and from 0.377 to 0.850 for GBM, adding
  about 0.013 to macro mAP from one condition.
- **Test release:** the pattern carries over. The release has 88 patients with genomics, 52 of them
  carriers. 69% of the carriers had a stroke before the anchor, against 71% in train+val. Among the
  270 test patients without genomics, 0.4% had one.

A common variant (CCL2, 39% of patients) cannot give every carrier a stroke within the record. This
pattern suggests the genomics was generated for patients selected by lifetime stroke status. It has
not been checked against the generator's source. The myocardial infarction and pneumonia associations
may come from the same selection or from age, and have not been adjusted for either.

## Handling

Genomics is left out of every model. A model that used it would score well on stroke in the test set
for the wrong reason, as with `HEALTHCARE_COVERAGE`. Any result that uses genomics is reported
separately.
