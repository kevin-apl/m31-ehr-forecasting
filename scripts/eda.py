"""Exploratory checks on the raw release: split integrity, test truncation rules, labels, history size.

Run with `uv run python scripts/eda.py`. Findings are summarised in docs/eda.md.
"""

import numpy as np
import pandas as pd

from ehrfc import data, paths

pd.set_option("display.width", 200)

EVENT_TABLES = {
    "allergies": "START",
    "careplans": "START",
    "conditions": "START",
    "devices": "START",
    "encounters": "START",
    "imaging_studies": "DATE",
    "immunizations": "DATE",
    "medications": "START",
    "observations": "DATE",
    "procedures": "DATE",
}
SPAN_TABLES = ["encounters", "medications", "careplans", "conditions", "allergies", "devices"]


def section(title: str) -> None:
    print(f"\n== {title} ==")


def split_membership(tv, te, sp):
    section("split membership per table")
    for name in data.TABLES:
        for label, d in (("train_val", tv[name]), ("test", te[name])):
            col = "Id" if name == "patients" else "PATIENT"
            counts = sp.reindex(d[col].unique()).value_counts(dropna=False).to_dict()
            print(f"{name:16s} {label:9s} patients={d[col].nunique():5d} splits={counts}")


def test_truncation(te, anc_te):
    section("test events relative to the given anchor date")
    for name, col in EVENT_TABLES.items():
        d = te[name]
        a = d["PATIENT"].map(anc_te)
        for c in (col, "STOP"):
            if c not in d:
                continue
            m = d[c].notna()
            print(f"{name:16s} {c:5s} n={m.sum():7d} on/after anchor={int((d[c][m] >= a[m]).sum())}")
    p = te["patients"]
    print("test DEATHDATE non-null:", int(p["DEATHDATE"].notna().sum()))


def spanning_records(tv, te, anc):
    section("records spanning the anchor: train/val simulation vs test")
    for name in SPAN_TABLES:
        d = tv[name]
        a = d["PATIENT"].map(anc)
        pre = d[d["START"] < a]
        null = pre["STOP"].isna().mean()
        span = (pre["STOP"] >= a[pre.index]).mean()
        print(f"{name:12s} train/val STOP null={null:.3f} + spanning={span:.3f} = {null + span:.3f} "
              f"| test STOP null={te[name]['STOP'].isna().mean():.3f}")


def patient_fields(tv, te, anc_te, last):
    section("patients.csv")
    p = tv["patients"].set_index("Id")
    pt = te["patients"].set_index("Id")
    dd = (p["DEATHDATE"] - last.reindex(p.index).dt.normalize()).dt.days.dropna()
    print(f"train/val deceased: {len(dd)}/{len(p)}; DEATHDATE - last encounter (days): "
          f"min={dd.min():.0f} median={dd.median():.0f} max={dd.max():.0f}")
    # Synthea documents HEALTHCARE_EXPENSES as a lifetime total. Fit expenses against years lived on
    # train/val, then ask which horizon explains the test values: age at the anchor (recomputed when
    # truncating) or age at the anchor + 5 years (left as the full-record total, i.e. leaking).
    years_tv = (last.reindex(p.index) - p["BIRTHDATE"]).dt.days / 365.25
    bins = np.arange(0, 115, 5)
    med = p["HEALTHCARE_EXPENSES"].groupby(pd.cut(years_tv, bins), observed=False).median()
    centers, ok = bins[:-1] + 2.5, med.notna().to_numpy()
    age_te = (anc_te.reindex(pt.index) - pt["BIRTHDATE"]).dt.days / 365.25
    young = age_te < 30
    for label, years in (("age at anchor", age_te), ("age at anchor + 5y", age_te + 5)):
        resid = np.log(pt["HEALTHCARE_EXPENSES"] / np.interp(years, centers[ok], med.to_numpy()[ok]))
        print(f"test HEALTHCARE_EXPENSES vs train/val curve at {label}: median log-residual "
              f"all={resid.median():+.3f}, age<30 (n={young.sum()})={resid[young].median():+.3f}")


def labels(tv, te, anc, sp, targets):
    section("target labels (first-ever diagnosis on/after anchor)")
    cond = tv["conditions"]
    first = cond.groupby(["PATIENT", "CODE"])["START"].min().reset_index()
    first = first[first["CODE"].isin(targets["CODE"])]
    first["post"] = first["START"] >= first["PATIENT"].map(anc)
    first["split"] = first["PATIENT"].map(sp)
    n = sp.value_counts()
    new = first[first["post"]].groupby(["CODE", "split"]).size().unstack(fill_value=0)
    prior = first[~first["post"]].groupby(["CODE", "split"]).size().unstack(fill_value=0)
    test_prior = te["conditions"].groupby("CODE")["PATIENT"].nunique()

    out = targets.set_index("CODE")[["DESCRIPTION"]].copy()
    out["DESCRIPTION"] = out["DESCRIPTION"].str.slice(0, 38)
    for s in ("train", "val"):
        out[f"new_{s}"] = new[s].reindex(out.index).fillna(0).astype(int)
        out[f"prev_{s}%"] = (100 * out[f"new_{s}"] / n[s]).round(1)
    out["prior_train"] = prior["train"].reindex(out.index).fillna(0).astype(int)
    out["prior_test"] = test_prior.reindex(out.index).fillna(0).astype(int)
    print(out.sort_values("new_train", ascending=False).to_string())

    per_patient = first[first["post"]].groupby("PATIENT").size().reindex(anc.index, fill_value=0)
    print(f"labels per patient: mean={per_patient.mean():.2f} max={per_patient.max()} "
          f"zero-label share={(per_patient == 0).mean():.3f}")

    Y = pd.crosstab(first.loc[first["post"], "PATIENT"], first.loc[first["post"], "CODE"]).clip(upper=1)
    corr = Y.corr()
    desc = targets.set_index("CODE")["DESCRIPTION"].str.slice(0, 32)
    print("label pairs with correlation > 0.8:")
    for i, a in enumerate(corr.columns):
        for b in corr.columns[i + 1:]:
            if corr.loc[a, b] > 0.8:
                print(f"  r={corr.loc[a, b]:.3f}  {desc[a]}  <->  {desc[b]}")


def history_and_vocab(tv, te, anc, sp):
    section("pre-anchor history size and vocabulary")
    tot_tv = pd.Series(0.0, index=anc.index)
    tot_te = pd.Series(0.0, index=sp[sp == "test"].index)
    for name, col in EVENT_TABLES.items():
        d = tv[name]
        pre = d[d[col] < d["PATIENT"].map(anc)]
        tot_tv = tot_tv.add(pre.groupby("PATIENT").size(), fill_value=0)
        tot_te = tot_te.add(te[name].groupby("PATIENT").size(), fill_value=0)
        code = "BODYSITE_CODE" if name == "imaging_studies" else "CODE"
        unseen = len(set(te[name][code]) - set(d[code]))
        print(f"{name:16s} codes train/val={d[code].nunique():4d} test={te[name][code].nunique():4d} test-only={unseen}")
    q = [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]
    print("events/patient train/val:", tot_tv.quantile(q).astype(int).to_dict())
    print("events/patient test     :", tot_te.quantile(q).astype(int).to_dict())

    o = tv["observations"]
    num = o[o["TYPE"] == "numeric"]
    print(f"observations: {o['TYPE'].value_counts().to_dict()}; numeric codes={num['CODE'].nunique()} "
          f"(unparseable={int(pd.to_numeric(num['VALUE'], errors='coerce').isna().sum())}); "
          f"text codes={o.loc[o['TYPE'] != 'numeric', 'CODE'].nunique()}")
    print(f"observation rows sharing a timestamp with another row: {o.duplicated(['PATIENT', 'DATE'], keep=False).mean():.3f}")


def optional_modalities(anc):
    section("imaging and genomics")
    im = pd.read_csv(paths.IMAGING_DIR / "manifest.csv", parse_dates=["study_date"])
    im_tv = im[im["split"] != "test"]
    print(f"imaging train/val files={len(im_tv)}, dated on/after anchor={int((im_tv['study_date'] >= im_tv['patient_id'].map(anc)).sum())}; "
          f"test files released={int(((im['split'] == 'test') & (im['action'] == 'copied')).sum())} "
          f"(post-anchor excluded by organisers={int((im['leak_safe'] == 'no').sum())})")
    gm = pd.read_csv(paths.GENOMICS_DIR / "manifest.csv")
    g = pd.read_csv(paths.GENOMICS_DIR / gm["released_as"].iloc[0])
    print(f"genomics files per split={gm['split'].value_counts().to_dict()}; variants per file={len(g)}")


def main():
    tv = {n: data.load_table(n, "train_val") for n in data.TABLES}
    te = {n: data.load_table(n, "test") for n in data.TABLES}
    sp = data.load_splits().set_index("Id")["split"]
    targets = data.load_targets()
    anc_te = data.load_test_anchors().set_index("Id")["anchor_date"]
    last = data.last_encounter(tv["encounters"])
    anc = data.compute_anchors(tv["encounters"]).dt.normalize()

    split_membership(tv, te, sp)
    test_truncation(te, anc_te)
    spanning_records(tv, te, anc)
    patient_fields(tv, te, anc_te, last)
    labels(tv, te, anc, sp, targets)
    history_and_vocab(tv, te, anc, sp)
    optional_modalities(anc)


if __name__ == "__main__":
    main()
