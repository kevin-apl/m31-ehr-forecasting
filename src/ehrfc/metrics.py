"""Per-condition and macro AUROC / average precision, with patient-bootstrap confidence intervals."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def per_condition(y_true: pd.DataFrame, y_score: pd.DataFrame) -> pd.DataFrame:
    """AUROC and AP for each column with both classes present; rows are condition codes."""
    y_score = y_score.loc[y_true.index, y_true.columns]
    rows = {}
    for c in y_true.columns:
        y, s = y_true[c].to_numpy(), y_score[c].to_numpy()
        if 0 < y.sum() < len(y):
            rows[c] = {"n_pos": int(y.sum()), "auroc": roc_auc_score(y, s), "ap": average_precision_score(y, s)}
    return pd.DataFrame.from_dict(rows, orient="index")


def macro(y_true: pd.DataFrame, y_score: pd.DataFrame) -> dict[str, float]:
    m = per_condition(y_true, y_score)
    return {"macro_auroc": m["auroc"].mean(), "map": m["ap"].mean()}


def bootstrap_macro(y_true: pd.DataFrame, y_score: pd.DataFrame, n: int = 500, seed: int = 0) -> pd.DataFrame:
    """Macro AUROC and mAP on `n` resamples of patients; conditions lacking a class in a resample are skipped."""
    rng = np.random.default_rng(seed)
    y, s = y_true.to_numpy(), y_score.loc[y_true.index, y_true.columns].to_numpy()
    out = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        yb, sb = y[idx], s[idx]
        ok = (yb.sum(0) > 0) & (yb.sum(0) < len(yb))
        out.append({
            "macro_auroc": np.mean([roc_auc_score(yb[:, j], sb[:, j]) for j in np.flatnonzero(ok)]),
            "map": np.mean([average_precision_score(yb[:, j], sb[:, j]) for j in np.flatnonzero(ok)]),
        })
    return pd.DataFrame(out)


def paired_bootstrap(y_true: pd.DataFrame, scores: dict[str, pd.DataFrame], reference: str, n: int = 1000,
                     seed: int = 0) -> pd.DataFrame:
    """Difference in macro AUROC and mAP between `reference` and every other model, on shared patient resamples.

    Every model is scored on the same resample, so patient-level noise common to all models cancels out of the
    difference. Rows are the other models; columns are each difference's mean and 95% interval.
    """
    rng = np.random.default_rng(seed)
    y = y_true.to_numpy()
    s = {k: v.loc[y_true.index, y_true.columns].to_numpy() for k, v in scores.items()}
    diffs = {k: [] for k in s if k != reference}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        yb = y[idx]
        ok = np.flatnonzero((yb.sum(0) > 0) & (yb.sum(0) < len(yb)))
        m = {k: (np.mean([roc_auc_score(yb[:, j], v[idx, j]) for j in ok]),
                 np.mean([average_precision_score(yb[:, j], v[idx, j]) for j in ok])) for k, v in s.items()}
        for k in diffs:
            diffs[k].append(np.subtract(m[reference], m[k]))
    rows = {}
    for k, d in diffs.items():
        d = np.array(d)
        lo, hi = np.quantile(d, [0.025, 0.975], axis=0)
        rows[k] = {"d_auroc": d[:, 0].mean(), "d_auroc_lo": lo[0], "d_auroc_hi": hi[0],
                   "d_map": d[:, 1].mean(), "d_map_lo": lo[1], "d_map_hi": hi[1]}
    return pd.DataFrame.from_dict(rows, orient="index")
