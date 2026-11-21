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
