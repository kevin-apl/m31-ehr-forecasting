"""Materialise the organisers' train/val/test splits in one leak-free layout, cut at each patient's anchor.

The patient assignment comes from patient_splits.csv unchanged (the ReadMe forbids making our own).
Train and val are truncated the way the organisers truncated test (see docs/leakage.md):

- keep events dated strictly before the anchor date (anchor = last encounter - 5 years, floored);
- keep records spanning the anchor, with their STOP blanked;
- drop fields that carry the future in every split: DEATHDATE, the lifetime cost totals, and the
  medication DISPENSES/TOTALCOST.

Test goes through the same function, which removes nothing from it but drops the same columns, so
all three splits share one schema. Labels are built from the full train/val conditions table.
"""

from pathlib import Path

import pandas as pd

from ehrfc import data, paths

SPLITS = ("train", "val", "test")

# Column that dates each event; an event is history if this falls before the anchor.
EVENT_DATE = {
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

LEAKY_COLUMNS = {
    "patients": ["DEATHDATE", "HEALTHCARE_EXPENSES", "HEALTHCARE_COVERAGE"],
    "medications": ["DISPENSES", "TOTALCOST"],
}


def train_val_anchors(encounters: pd.DataFrame) -> pd.Series:
    """Anchor date per patient, floored to midnight so events on the anchor day count as future."""
    return data.compute_anchors(encounters).dt.normalize()


def truncate(df: pd.DataFrame, name: str, anchors: pd.Series) -> pd.DataFrame:
    """Cut one table at each patient's anchor and drop its leaky columns."""
    if name == "patients":
        return df.drop(columns=LEAKY_COLUMNS["patients"])
    anchor = df["PATIENT"].map(anchors)
    if anchor.isna().any():
        raise ValueError(f"{name}: {df.loc[anchor.isna(), 'PATIENT'].nunique()} patients have no anchor")
    out = df[df[EVENT_DATE[name]] < anchor].copy()
    if "STOP" in out:
        out["STOP"] = out["STOP"].where(out["STOP"] < anchor[out.index])
    return out.drop(columns=LEAKY_COLUMNS.get(name, []))


def build_labels(conditions: pd.DataFrame, anchors: pd.Series, codes: list[str]) -> pd.DataFrame:
    """One row per anchored patient, one 0/1 column per target code: first-ever diagnosis on/after the anchor."""
    cond = conditions[conditions["CODE"].isin(codes)]
    first = cond.groupby(["PATIENT", "CODE"])["START"].min().reset_index()
    new = first[first["START"] >= first["PATIENT"].map(anchors)]
    labels = pd.crosstab(new["PATIENT"], new["CODE"]).clip(upper=1)
    labels = labels.reindex(index=anchors.index, columns=codes, fill_value=0).astype("int8")
    labels.index.name = "patient_id"
    labels.columns.name = None
    return labels


def _modality_files(split: str, ids: pd.Index, anchors: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Released imaging (dated before the anchor) and genomics files for one split's patients."""
    im = pd.read_csv(paths.IMAGING_DIR / "manifest.csv", parse_dates=["study_date"])
    im = im[(im["split"] == split) & (im["action"] == "copied") & im["patient_id"].isin(ids)]
    im = im[im["study_date"] < im["patient_id"].map(anchors)]
    imaging = pd.DataFrame({"patient_id": im["patient_id"], "study_date": im["study_date"].dt.date,
                            "path": "imaging/" + im["released_as"]})
    gm = pd.read_csv(paths.GENOMICS_DIR / "manifest.csv")
    gm = gm[(gm["split"] == split) & gm["patient_id"].isin(ids)]
    genomics = pd.DataFrame({"patient_id": gm["patient_id"], "path": "genomics/" + gm["released_as"]})
    return imaging, genomics


def build(out_dir: Path = paths.SPLITS_DIR) -> dict[str, dict]:
    """Write <out_dir>/<split>/ for train, val and test; return per-split row counts for reporting."""
    assignment = data.load_splits().set_index("Id")["split"]
    codes = data.load_targets()["CODE"].tolist()
    tv = {n: data.load_table(n, "train_val") for n in data.TABLES}
    te = {n: data.load_table(n, "test") for n in data.TABLES}
    anchors = pd.concat([train_val_anchors(tv["encounters"]),
                         data.load_test_anchors().set_index("Id")["anchor_date"]])

    summary = {}
    for split in SPLITS:
        ids = assignment.index[assignment == split]
        src = te if split == "test" else tv
        split_anchors = anchors.reindex(ids)
        if split_anchors.isna().any():
            raise ValueError(f"{split}: {split_anchors.isna().sum()} patients have no anchor")
        d = out_dir / split
        d.mkdir(parents=True, exist_ok=True)

        counts = {}
        for name in data.TABLES:
            df = src[name]
            df = df[df["Id" if name == "patients" else "PATIENT"].isin(ids)]
            cut = truncate(df, name, split_anchors)
            cut.to_parquet(d / f"{name}.parquet", index=False)
            counts[name] = (len(df), len(cut))

        split_anchors.rename("anchor_date").rename_axis("Id").dt.date.to_csv(d / "anchors.csv")
        if split != "test":
            build_labels(src["conditions"][src["conditions"]["PATIENT"].isin(ids)], split_anchors, codes).to_csv(
                d / "labels.csv")
        imaging, genomics = _modality_files(split, ids, split_anchors)
        imaging.to_csv(d / "imaging_files.csv", index=False)
        genomics.to_csv(d / "genomics_files.csv", index=False)
        summary[split] = {"patients": len(ids), "tables": counts, "imaging": len(imaging), "genomics": len(genomics)}
    return summary
