"""One-row-per-patient features for the tabular baselines, built from data/splits/<split>/.

Every input table there is already cut at the anchor, so features cannot see the outcome window.
Which codes become columns (the vocabulary) is fitted on train and reused for val and test.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ehrfc import data, paths

# Tables whose events become per-code counts, and the column holding the code.
COUNT_TABLES = {
    "conditions": "CODE",
    "medications": "CODE",
    "procedures": "CODE",
    "immunizations": "CODE",
    "careplans": "CODE",
    "allergies": "CODE",
    "devices": "CODE",
    "encounters": "CODE",
    "imaging_studies": "BODYSITE_CODE",
}
MIN_PATIENTS = 10  # a code becomes a column only if at least this many train patients have it
YEAR = pd.Timedelta(days=365.25)


@dataclass
class Vocab:
    codes: dict[str, list[str]] = field(default_factory=dict)  # table -> count-feature codes
    numeric_obs: list[str] = field(default_factory=list)  # observation codes with a numeric latest value
    text_obs: list[tuple[str, str]] = field(default_factory=list)  # (code, value) pairs for one-hot latest value
    races: list[str] = field(default_factory=list)
    counties: list[str] = field(default_factory=list)


def load_split(split: str) -> tuple[dict[str, pd.DataFrame], pd.Series]:
    d = paths.SPLITS_DIR / split
    tables = {n: pd.read_parquet(d / f"{n}.parquet") for n in data.TABLES}
    anchors = pd.read_csv(d / "anchors.csv", parse_dates=["anchor_date"]).set_index("Id")["anchor_date"]
    return tables, anchors


def load_labels(split: str) -> pd.DataFrame:
    labels = pd.read_csv(paths.SPLITS_DIR / split / "labels.csv", index_col="patient_id")
    labels.columns = labels.columns.astype(str)
    return labels


def _common(df: pd.Series, min_patients: int) -> list[str]:
    return sorted(df[df >= min_patients].index.astype(str))


def fit_vocab(tables: dict[str, pd.DataFrame], min_patients: int = MIN_PATIENTS) -> Vocab:
    v = Vocab()
    for name, col in COUNT_TABLES.items():
        v.codes[name] = _common(tables[name].groupby(col)["PATIENT"].nunique(), min_patients)
    obs = tables["observations"]
    num = obs[obs["TYPE"] == "numeric"]
    v.numeric_obs = _common(num.groupby("CODE")["PATIENT"].nunique(), min_patients)
    latest_txt = _latest(obs[obs["TYPE"] != "numeric"])
    pairs = latest_txt.groupby(["CODE", "VALUE"])["PATIENT"].nunique()
    v.text_obs = sorted(k for k, n in pairs.items() if n >= min_patients)
    v.races = sorted(tables["patients"]["RACE"].value_counts().loc[lambda s: s >= min_patients].index)
    v.counties = sorted(tables["patients"]["COUNTY"].value_counts().loc[lambda s: s >= min_patients].index)
    return v


def _latest(obs: pd.DataFrame) -> pd.DataFrame:
    """Each patient's most recent row per observation code."""
    return obs.sort_values("DATE").drop_duplicates(["PATIENT", "CODE"], keep="last")


def build_features(tables: dict[str, pd.DataFrame], anchors: pd.Series, v: Vocab) -> pd.DataFrame:
    """Feature matrix indexed by patient Id, in `anchors` order. Absent values are NaN only where noted."""
    ids = anchors.index
    blocks = []

    p = tables["patients"].set_index("Id").reindex(ids)
    demo = pd.DataFrame(index=ids)
    demo["age"] = (anchors - p["BIRTHDATE"]) / YEAR
    demo["male"] = (p["GENDER"] == "M").astype(float)
    demo["hispanic"] = (p["ETHNICITY"] == "hispanic").astype(float)
    for r in v.races:
        demo[f"race:{r}"] = (p["RACE"] == r).astype(float)
    # The anchor date is given for test patients. It nearly identifies who survives the window
    # (survivors' anchors cluster in 2015-16); kept as an input and reported as a task artefact.
    demo["anchor_year"] = anchors.dt.year + (anchors.dt.day_of_year - 1) / 365.25
    # MARITAL is M, S or blank (blank under about age 22 at the anchor); it does not predict death
    # or any label beyond age and sex.
    demo["marital:M"] = (p["MARITAL"] == "M").astype(float)
    demo["marital:S"] = (p["MARITAL"] == "S").astype(float)
    demo["lat"] = p["LAT"]
    demo["lon"] = p["LON"]
    for c in v.counties:
        demo[f"county:{c}"] = (p["COUNTY"] == c).astype(float)
    blocks.append(demo)

    # log(1 + count) of each vocabulary code per table
    for name, col in COUNT_TABLES.items():
        df = tables[name]
        counts = df.groupby(["PATIENT", df[col].astype(str)]).size().unstack(fill_value=0)
        counts = counts.reindex(index=ids, columns=v.codes[name], fill_value=0)
        counts.columns = [f"{name}:{c}" for c in counts.columns]
        blocks.append(np.log1p(counts.astype(float)))

    # conditions: years since last recorded (NaN if never), and still active at the anchor (STOP blank)
    cond = tables["conditions"][tables["conditions"]["CODE"].isin(v.codes["conditions"])]
    last = cond.groupby(["PATIENT", "CODE"])["START"].max().unstack()
    last = last.reindex(index=ids, columns=v.codes["conditions"])
    recency = last.rsub(anchors, axis=0) / YEAR
    recency.columns = [f"cond_years_since:{c}" for c in recency.columns]
    active = cond[cond["STOP"].isna()].groupby(["PATIENT", "CODE"]).size().unstack(fill_value=0)
    active = (active.reindex(index=ids, columns=v.codes["conditions"], fill_value=0) > 0).astype(float)
    active.columns = [f"cond_active:{c}" for c in active.columns]
    blocks += [recency, active]

    # utilisation: encounters overall, by class, and in the last 1 and 5 years; length of history
    enc = tables["encounters"]
    years_before = (enc["PATIENT"].map(anchors) - enc["START"]) / YEAR
    util = pd.DataFrame(index=ids)
    util["enc_last_1y"] = np.log1p(enc[years_before <= 1].groupby("PATIENT").size().reindex(ids, fill_value=0))
    util["enc_last_5y"] = np.log1p(enc[years_before <= 5].groupby("PATIENT").size().reindex(ids, fill_value=0))
    by_class = enc.groupby(["PATIENT", "ENCOUNTERCLASS"]).size().unstack(fill_value=0).reindex(index=ids, fill_value=0)
    for c in sorted(by_class.columns):
        util[f"enc_class:{c}"] = np.log1p(by_class[c])
    util["history_years"] = years_before.groupby(enc["PATIENT"]).max().reindex(ids)  # NaN if no encounters
    blocks.append(util)

    # observations: latest numeric value per code (NaN if never measured), one-hot latest text value
    obs = tables["observations"]
    num = _latest(obs[(obs["TYPE"] == "numeric") & obs["CODE"].isin(v.numeric_obs)])
    labs = num.assign(VALUE=pd.to_numeric(num["VALUE"])).pivot(index="PATIENT", columns="CODE", values="VALUE")
    labs = labs.reindex(index=ids, columns=v.numeric_obs)
    labs.columns = [f"obs_latest:{c}" for c in labs.columns]
    txt = _latest(obs[obs["TYPE"] != "numeric"]).set_index(["PATIENT", "CODE"])["VALUE"]
    onehot = pd.DataFrame(index=ids)
    for code, value in v.text_obs:
        hit = txt.xs(code, level="CODE") == value if code in txt.index.get_level_values("CODE") else pd.Series(dtype=bool)
        onehot[f"obs_text:{code}={value}"] = hit.reindex(ids, fill_value=False).astype(float)
    blocks += [labs, onehot]

    return pd.concat(blocks, axis=1).astype("float64")


def prior_diagnoses(tables: dict[str, pd.DataFrame], anchors: pd.Series, codes: list[str]) -> pd.DataFrame:
    """True where the patient's pre-anchor history already has the target code, so its label must be 0."""
    cond = tables["conditions"]
    hit = cond[cond["CODE"].isin(codes)].groupby(["PATIENT", "CODE"]).size().unstack(fill_value=0) > 0
    return hit.reindex(index=anchors.index, columns=codes, fill_value=False)
