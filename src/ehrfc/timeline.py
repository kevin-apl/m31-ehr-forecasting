"""Patient timelines as token sequences for the transformer.

One token per clinical event, named by table and code (`conditions:44054006`). A numeric observation
is followed by a decile token (`Q0`..`Q9`, edges fitted per code on the pretraining corpus); a text
observation becomes one token per common (code, value) pair. Events are grouped by calendar day, each
new day opens with a log-scale gap token, and within a day the order is canonical (table, then code),
because the export order inside a visit is arbitrary. Every token also carries the age in whole years.

A model input is a prefix followed by a window of the timeline:

    [BOS] sex race ethnicity marital county [HIST] <distinct conditions first diagnosed before the window> [TL] <window>

so chronic diagnoses survive cropping a long history. Fine-tuning inputs end with the gap from the last
event to the anchor, optionally the anchor's calendar year, and [ANCHOR], whose hidden state feeds the
classifier.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# table -> (date column, code column); the order also fixes the order of events within a day
EVENT_TABLES = {
    "encounters": ("START", "CODE"),
    "conditions": ("START", "CODE"),
    "allergies": ("START", "CODE"),
    "procedures": ("DATE", "CODE"),
    "imaging_studies": ("DATE", "BODYSITE_CODE"),
    "observations": ("DATE", "CODE"),
    "immunizations": ("DATE", "CODE"),
    "medications": ("START", "CODE"),
    "careplans": ("START", "CODE"),
    "devices": ("START", "CODE"),
}
SPECIALS = ["[PAD]", "[BOS]", "[HIST]", "[TL]", "[ANCHOR]"]
PAD = 0
GAP_DAYS = [1, 7, 30, 90, 180, 365, 730, 1825]  # gap token k covers [GAP_DAYS[k], GAP_DAYS[k+1]) days
N_BINS = 10
MAX_AGE = 110
NO_AGE = MAX_AGE + 1  # age slot for prefix tokens, which have no date
N_AGES = NO_AGE + 1
DAY = pd.Timedelta(days=1)
YEAR = pd.Timedelta(days=365.25)
# MARITAL is blank under about age 22 at the anchor; county stands in for the patient's location.
DEMOGRAPHICS = {"sex": "GENDER", "race": "RACE", "ethnicity": "ETHNICITY", "marital": "MARITAL", "county": "COUNTY"}


@dataclass
class Vocab:
    tokens: list[str]
    bins: dict[str, list[float]] = field(default_factory=dict)  # numeric observation token -> decile edges
    years: tuple[int, int] = (0, 0)  # anchor years with their own token; others are clipped into the range

    def __post_init__(self):
        self.index = {t: i for i, t in enumerate(self.tokens)}

    def __len__(self):
        return len(self.tokens)

    def id(self, token: str) -> int:
        return self.index[token]

    def to_dict(self) -> dict:
        return {"tokens": self.tokens, "bins": self.bins, "years": list(self.years)}

    @classmethod
    def from_dict(cls, d: dict) -> "Vocab":
        return cls(d["tokens"], d["bins"], tuple(d["years"]))


def demographic_values(patients: pd.DataFrame, col: str) -> pd.Series:
    return patients[col].astype("string").fillna("blank")


def gap_token(days: int) -> str:
    return f"gap:{GAP_DAYS[max(np.searchsorted(GAP_DAYS, days, side='right') - 1, 0)]}d"


def events(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """All events as rows of PATIENT, DAY (date), RANK (table order), NAME (`table:code`), VALUE, TEXT.

    VALUE holds a numeric observation's value, TEXT a text observation's value; both are NA elsewhere.
    """
    parts = []
    for rank, (name, (date_col, code_col)) in enumerate(EVENT_TABLES.items()):
        df = tables[name]
        part = pd.DataFrame({
            "PATIENT": df["PATIENT"].astype(str).to_numpy(),
            "DAY": df[date_col].dt.normalize().to_numpy(),
            "RANK": rank,
            "NAME": (name + ":" + df[code_col].astype(str)).to_numpy(),
            "VALUE": np.nan,
            "TEXT": pd.Series(pd.NA, index=df.index, dtype="string").to_numpy(),
        })
        if name == "observations":
            numeric = (df["TYPE"] == "numeric").to_numpy()
            part.loc[numeric, "VALUE"] = pd.to_numeric(df["VALUE"][numeric]).to_numpy()
            part.loc[~numeric, "TEXT"] = df["VALUE"][~numeric].astype("string").to_numpy()
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    out["TEXT"] = out["TEXT"].astype("string")
    return out


def fit_vocab(ev: pd.DataFrame, patients: pd.DataFrame, anchors: pd.Series, min_patients: int = 5) -> Vocab:
    """Vocabulary and decile edges from the pretraining corpus; codes rarer than `min_patients` map to UNK."""
    def common(keys: pd.Series, ids: pd.Series) -> list[str]:
        n = ids.groupby(keys).nunique()
        return sorted(n[n >= min_patients].index)

    numeric = ev["VALUE"].notna()
    text = ev["TEXT"].notna()
    names = common(ev["NAME"], ev["PATIENT"])
    text_names = common(ev.loc[text, "NAME"] + "=" + ev.loc[text, "TEXT"], ev.loc[text, "PATIENT"])
    bins = {}
    for name, values in ev.loc[numeric & ev["NAME"].isin(names)].groupby("NAME")["VALUE"]:
        bins[name] = np.unique(np.quantile(values, np.linspace(0, 1, N_BINS + 1)[1:-1])).tolist()

    demo = []
    for prefix, col in DEMOGRAPHICS.items():
        demo += [f"{prefix}:{v}" for v in common(demographic_values(patients, col), patients["Id"])] + [f"{prefix}:[UNK]"]
    years = (int(anchors.dt.year.min()), int(anchors.dt.year.max()))
    tokens = (SPECIALS + [f"gap:{d}d" for d in GAP_DAYS] + [f"Q{k}" for k in range(N_BINS)] + demo
              + [f"year:{y}" for y in range(years[0], years[1] + 1)]
              + [f"{t}:[UNK]" for t in EVENT_TABLES] + names + text_names)
    return Vocab(tokens, bins, years)


@dataclass
class Timeline:
    """One patient's encoded history. `tokens` and `ages` cover the dated timeline only."""
    tokens: np.ndarray  # int32
    ages: np.ndarray  # int16, age in whole years at each token
    day_starts: np.ndarray  # positions where a new day begins; windows start at one of these
    demo: np.ndarray  # demographic token ids
    cond_tokens: np.ndarray  # distinct condition tokens, in order of first diagnosis
    cond_first: np.ndarray  # position of each one's first diagnosis in `tokens`
    anchor: np.ndarray | None = None  # [gap to anchor, year] token ids, fine-tuning only
    anchor_age: int = NO_AGE


def _token_ids(ev: pd.DataFrame, vocab: Vocab) -> tuple[np.ndarray, np.ndarray]:
    """Event token id per row, and the decile token id (or -1) for numeric observations."""
    table = ev["NAME"].str.split(":", n=1).str[0]
    unk = (table + ":[UNK]").map(vocab.index)
    tok = ev["NAME"].map(vocab.index)
    text_tok = (ev["NAME"] + "=" + ev["TEXT"]).map(vocab.index)
    tok = text_tok.fillna(tok).fillna(unk).astype("int32").to_numpy()

    q = np.full(len(ev), -1, dtype="int32")
    q0 = vocab.id("Q0")
    values = ev["VALUE"].to_numpy()
    numeric = np.flatnonzero(~np.isnan(values))
    for name, pos in pd.Series(numeric).groupby(ev["NAME"].to_numpy()[numeric]):
        if name in vocab.bins:
            q[pos] = q0 + np.searchsorted(vocab.bins[name], values[pos], side="right")
    return tok, q


def encode(ev: pd.DataFrame, patients: pd.DataFrame, vocab: Vocab, anchors: pd.Series | None = None) -> dict[str, Timeline]:
    """Encode every patient in `patients`. With `anchors`, events must all fall before each anchor."""
    ev = ev.sort_values(["PATIENT", "DAY", "RANK", "NAME"], kind="stable").reset_index(drop=True)
    birth = patients.set_index("Id")["BIRTHDATE"]
    if anchors is not None:
        late = ev["DAY"] >= ev["PATIENT"].map(anchors)
        if late.any():
            raise ValueError(f"{late.sum()} events on or after the anchor reached encode()")
    tok, q = _token_ids(ev, vocab)
    age = ((ev["DAY"] - ev["PATIENT"].map(birth)) / YEAR).clip(0, MAX_AGE).astype("int16").to_numpy()
    day = ev["DAY"].to_numpy()
    cond_lo, cond_hi = _table_range(vocab, "conditions")

    ids, first_row, n_rows = np.unique(ev["PATIENT"].to_numpy(), return_index=True, return_counts=True)
    bounds = {pid: (lo, lo + n) for pid, lo, n in zip(ids, first_row, n_rows)}
    demo_values = pd.DataFrame({c: demographic_values(patients, c) for c in DEMOGRAPHICS.values()})
    out = {}
    for row, p in patients.reset_index(drop=True).iterrows():
        pid = p["Id"]
        lo, hi = bounds.get(pid, (0, 0))
        toks, ages, starts = [], [], []
        prev = None
        for i in range(lo, hi):
            if day[i] != prev:
                starts.append(len(toks))
                if prev is not None:
                    toks.append(vocab.id(gap_token(int((day[i] - prev) / np.timedelta64(1, "D")))))
                    ages.append(age[i])
                prev = day[i]
            toks.append(tok[i])
            ages.append(age[i])
            if q[i] >= 0:
                toks.append(q[i])
                ages.append(age[i])
        toks = np.asarray(toks, dtype="int32")
        is_cond = (toks >= cond_lo) & (toks < cond_hi)
        cond_tokens, first = np.unique(toks[is_cond], return_index=True)
        first = np.flatnonzero(is_cond)[first]
        order = np.argsort(first)
        demo = [vocab.index.get(f"{k}:{demo_values[c].iloc[row]}", vocab.id(f"{k}:[UNK]"))
                for k, c in DEMOGRAPHICS.items()]
        tl = Timeline(toks, np.asarray(ages, dtype="int16"), np.asarray(starts, dtype="int32"),
                      np.asarray(demo, dtype="int32"), cond_tokens[order].astype("int32"), first[order].astype("int32"))
        if anchors is not None:
            anchor = anchors[pid]
            last = day[hi - 1] if hi > lo else p["BIRTHDATE"].normalize().to_datetime64()
            gap = int((anchor.to_datetime64() - last) / np.timedelta64(1, "D"))
            year = min(max(anchor.year, vocab.years[0]), vocab.years[1])
            tl.anchor = np.asarray([vocab.id(gap_token(gap)), vocab.id(f"year:{year}")], dtype="int32")
            tl.anchor_age = int(min(max((anchor - p["BIRTHDATE"]) / YEAR, 0), MAX_AGE))
        out[pid] = tl
    return out


def _table_range(vocab: Vocab, table: str) -> tuple[int, int]:
    """Token id range [lo, hi) of one table's codes (UNK excluded); codes are stored sorted by name."""
    ids = [i for t, i in vocab.index.items() if t.startswith(table + ":") and not t.endswith("[UNK]")]
    lo, hi = min(ids), max(ids) + 1
    assert hi - lo == len(ids), f"{table} tokens are not contiguous"
    return lo, hi


def prefix_len(max_cond: int, n_demo: int = len(DEMOGRAPHICS)) -> int:
    """Upper bound on the prefix length: [BOS], demographics (plus any tokens a data package appends to them,
    such as genomics), [HIST], conditions, [TL]."""
    return 3 + n_demo + max_cond


def window_start(tl: Timeline, start: int) -> int:
    """Move a window start forward to the next day boundary, so a window opens on a visit if it can.

    Within the last day there is no later boundary, so the start stays where it is.
    """
    i = np.searchsorted(tl.day_starts, start)
    return int(tl.day_starts[i]) if i < len(tl.day_starts) else start


def assemble(tl: Timeline, start: int, end: int, vocab: Vocab, max_cond: int = 64,
             anchor: bool = False, year: bool = True) -> tuple[np.ndarray, np.ndarray, int]:
    """Tokens and ages of prefix + timeline[start:end] (+ anchor suffix); returns them and the prefix length."""
    hist = tl.cond_tokens[tl.cond_first < start][-max_cond:]
    prefix = np.concatenate([[vocab.id("[BOS]")], tl.demo, [vocab.id("[HIST]")], hist, [vocab.id("[TL]")]])
    parts, ages = [prefix, tl.tokens[start:end]], [np.full(len(prefix), NO_AGE), tl.ages[start:end]]
    if anchor:
        suffix = np.concatenate([tl.anchor if year else np.delete(tl.anchor, 1), [vocab.id("[ANCHOR]")]])
        parts.append(suffix)
        ages.append(np.full(len(suffix), tl.anchor_age))
    return np.concatenate(parts).astype("int64"), np.concatenate(ages).astype("int64"), len(prefix)
