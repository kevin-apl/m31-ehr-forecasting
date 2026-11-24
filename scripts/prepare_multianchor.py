"""Extra training anchors for fine-tuning: each fit patient also gets anchors 1, 2, ... years before their own.

    uv run python scripts/prepare_multianchor.py                 # -> data/processed/timelines_multianchor/
    uv run python scripts/train_transformer.py finetune --init pretrained --data timelines_multianchor

The task fixes one anchor per patient, five years before the last encounter, and val/test are scored only
there. Train timelines run on to the last encounter, so an anchor k years earlier still has a fully
observed five-year window: [anchor - k years, last encounter - k years]. Inputs are the events before the
shifted anchor (a subset of data/splits/train, so nothing past the official anchor), and labels are
first-ever diagnoses inside the shifted window, from the full train conditions table. Dev, val and test are
untouched and still come from data/processed/timelines.

Shifted windows stop k years before the end of the record, where many fatal diagnoses fall (myocardial
infarction, stroke), so their label mix differs from the official anchor's. Each shifted input therefore
ends with a `shift:<k>y` token after the anchor year; official-anchor inputs have none and are identical to
the main package. The vocabulary is the main one with those tokens appended, so every other id is unchanged
and the pretrained checkpoint still applies.
"""

import argparse
import json
import pickle

import numpy as np
import pandas as pd

from ehrfc import data, features, paths, timeline

MAIN = paths.PROCESSED_DIR / "timelines"
OUT = paths.PROCESSED_DIR / "timelines_multianchor"


def first_diagnoses(conditions: pd.DataFrame, codes: list[str]) -> pd.DataFrame:
    cond = conditions[conditions["CODE"].isin(codes)]
    return cond.groupby(["PATIENT", "CODE"])["START"].min().reset_index()


def window_labels(first: pd.DataFrame, anchors: pd.Series, ends: pd.Series, ids: pd.Index,
                  codes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Labels (first diagnosis in [anchor, end]) and priors (first diagnosis before the anchor), per patient."""
    f = first[first["PATIENT"].isin(ids)]
    a, e = f["PATIENT"].map(anchors), f["PATIENT"].map(ends)

    def table(mask):
        hit = pd.crosstab(f.loc[mask, "PATIENT"], f.loc[mask, "CODE"]).clip(upper=1)
        return hit.reindex(index=ids, columns=codes, fill_value=0).astype(bool)

    return table((f["START"] >= a) & (f["START"] <= e)), table(f["START"] < a)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shifts", type=int, nargs="+", default=[1, 2, 3], help="years before the official anchor")
    args = parser.parse_args()
    shifts = sorted(set(args.shifts) - {0})

    vocab = timeline.Vocab.from_dict(json.loads((MAIN / "vocab.json").read_text()))
    vocab = timeline.Vocab(vocab.tokens + [f"shift:{k}y" for k in shifts], vocab.bins, vocab.years)
    dev_ids = pd.Index(pd.read_csv(MAIN / "dev_ids.csv")["Id"])
    codes = data.load_targets()["CODE"].tolist()

    tables, anchors = features.load_split("train")
    fit_ids = anchors.index.difference(dev_ids)
    ev = timeline.events(tables)
    ev = ev[ev["PATIENT"].isin(fit_ids)]
    patients = tables["patients"].set_index("Id").loc[fit_ids]
    raw = {n: data.load_table(n, "train_val") for n in ("conditions", "encounters")}
    last = data.last_encounter(raw["encounters"]).loc[fit_ids]
    first = first_diagnoses(raw["conditions"], codes)

    tls, rows, labels, priors = {}, [], [], []
    for k in [0, *shifts]:
        a = anchors.loc[fit_ids] - pd.DateOffset(years=k)
        end = last - pd.DateOffset(years=k)
        ids = fit_ids[(patients["BIRTHDATE"] < a).to_numpy()]
        a, end = a.loc[ids], end.loc[ids]
        enc = timeline.encode(ev[ev["DAY"] < ev["PATIENT"].map(a)].pipe(lambda d: d[d["PATIENT"].isin(ids)]),
                              patients.loc[ids].reset_index(), vocab, a)
        y, prior = window_labels(first, a, end, ids, codes)
        if k == 0:  # the official anchor must reproduce data/splits exactly
            official = features.load_labels("train").loc[ids, codes].astype(bool)
            assert (y.to_numpy() == official.to_numpy()).all(), "shift 0 labels differ from data/splits"
            official_prior = features.prior_diagnoses(tables, anchors, codes).loc[ids]
            assert (prior.to_numpy() == official_prior.to_numpy()).all(), "shift 0 priors differ from data/splits"
        for pid, tl in enc.items():
            if k:
                tl.anchor = np.append(tl.anchor, vocab.id(f"shift:{k}y")).astype("int32")
            tls[f"{pid}@{k}"] = tl
        example = pd.Index([f"{pid}@{k}" for pid in ids], name="example_id")
        rows.append(pd.DataFrame({"patient_id": ids, "shift": k, "anchor_date": a.to_numpy()}, index=example))
        labels.append(y.set_axis(example))
        priors.append(prior.set_axis(example))
        at_risk = ~prior.to_numpy()
        print(f"shift {k}y: {len(ids)} examples ({len(fit_ids) - len(ids)} patients born after the anchor), "
              f"new diagnoses per example {y.to_numpy().sum(1).mean():.2f}, "
              f"positive rate among at-risk {y.to_numpy()[at_risk].mean():.4f}")

    examples, labels, priors = pd.concat(rows), pd.concat(labels).astype("int8"), pd.concat(priors)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "vocab.json").write_text(json.dumps(vocab.to_dict()))
    with open(OUT / "fit.pkl", "wb") as f:
        pickle.dump(tls, f, protocol=pickle.HIGHEST_PROTOCOL)
    examples.to_csv(OUT / "fit_examples.csv")
    labels.to_csv(OUT / "fit_labels.csv")
    priors.to_csv(OUT / "fit_prior.csv")

    names = data.load_targets().set_index("CODE")["DESCRIPTION"]
    at_risk = labels.where(~priors)
    rate = at_risk.groupby(examples["shift"]).mean().T
    rate.index = [names[c][:40] for c in rate.index]
    print("\npositive rate among at-risk examples, by shift (largest spread first):")
    print(rate.loc[(rate.max(axis=1) - rate.min(axis=1)).sort_values(ascending=False).index].head(12).round(4).to_string())
    print(f"\n{len(examples)} examples from {examples['patient_id'].nunique()} patients, written to {OUT}")


if __name__ == "__main__":
    main()
