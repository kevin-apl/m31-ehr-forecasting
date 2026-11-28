"""Tabular baselines: prevalence, age+sex, logistic regression and gradient boosting, one model per condition.

Run with `uv run python scripts/baseline.py` after `scripts/build_splits.py`. Each condition's model is
trained on the train patients who do not already have it, and predictions for patients who do are set
to 0 (a prior diagnosis rules out a positive label). Hyperparameters are chosen by 3-fold CV on train,
one setting per model family shared by all conditions; val is only scored, never used for fitting or
selection. Writes per-condition val metrics and masked test predictions to outputs/baseline/.

`--genomics` adds one 0/1 column per gene carrying a pathogenic variant (ehrfc.genomics; patients without a
genomics file get 0), fits only logreg and gbm, and writes every output with a `_genomics` suffix
(`baseline:gbm_genomics` in compare_models.py). Carrier status encodes stroke; see docs/genomics.md.

`--no-year` drops the `anchor_year` column (see features.py: it nearly identifies who survives the window),
fits only logreg and gbm, and adds a `_noyear` suffix, after `_genomics` when both are given.
"""

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ehrfc import data, features, genomics, metrics, paths

OUT = paths.REPO_ROOT / "outputs" / "baseline"
SEED = 0

GRIDS = {
    "logreg": [{"C": c} for c in (0.001, 0.01, 0.1)],
    "gbm": [
        {"learning_rate": 0.05, "max_iter": 200, "max_depth": 3},
        {"learning_rate": 0.05, "max_iter": 400, "max_depth": 2},
        {"learning_rate": 0.03, "max_iter": 300, "max_depth": 4},
    ],
}


def make_model(family: str, params: dict):
    if family == "logreg":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             LogisticRegression(max_iter=3000, **params))
    if family == "gbm":
        return HistGradientBoostingClassifier(min_samples_leaf=20, l2_regularization=1.0, early_stopping=False,
                                              random_state=SEED, **params)
    if family == "age_sex":
        return HistGradientBoostingClassifier(max_depth=2, max_iter=100, learning_rate=0.05, random_state=SEED)
    raise ValueError(family)


def columns_for(family: str, X: pd.DataFrame) -> list[str]:
    return ["age", "male"] if family == "age_sex" else X.columns.tolist()


def fit_score(family: str, params: dict, X_fit: np.ndarray, y: np.ndarray, X_score: np.ndarray) -> np.ndarray:
    """Fit on the columns observed at least once in X_fit and return P(y=1) for X_score.

    A column can be all-missing among the rows a model sees: at-risk patients never had the condition,
    so its own years-since column is empty. HistGradientBoosting cannot bin such a column.
    """
    keep = ~np.isnan(X_fit).all(axis=0)
    return make_model(family, params).fit(X_fit[:, keep], y).predict_proba(X_score[:, keep])[:, 1]


def cv_ap(family: str, params: dict, X: pd.DataFrame, Y: pd.DataFrame, prior: pd.DataFrame) -> float:
    """Mean over conditions of 3-fold CV average precision on at-risk train patients."""
    cols, scores = columns_for(family, X), []
    for c in Y.columns:
        at_risk = ~prior[c]
        Xc, yc = X.loc[at_risk, cols].to_numpy(), Y.loc[at_risk, c].to_numpy()
        folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
        for tr, te in folds.split(Xc, yc):
            scores.append(average_precision_score(yc[te], fit_score(family, params, Xc[tr], yc[tr], Xc[te])))
    return float(np.mean(scores))


def fit_predict(family: str, params: dict, X: pd.DataFrame, Y: pd.DataFrame, prior: pd.DataFrame,
                targets: dict[str, tuple[pd.DataFrame, pd.DataFrame]]) -> dict[str, pd.DataFrame]:
    """Fit one model per condition on at-risk train patients; return masked scores for each target split."""
    cols = columns_for(family, X)
    out = {name: pd.DataFrame(0.0, index=Xs.index, columns=Y.columns) for name, (Xs, _) in targets.items()}
    for c in Y.columns:
        at_risk = ~prior[c]
        y = Y.loc[at_risk, c].to_numpy()
        if family == "prevalence":
            for name, (Xs, _) in targets.items():
                out[name][c] = y.mean()
        else:
            X_all = np.vstack([Xs[cols].to_numpy() for Xs, _ in targets.values()])
            scores = fit_score(family, params, X.loc[at_risk, cols].to_numpy(), y, X_all)
            bounds = np.cumsum([0] + [len(Xs) for Xs, _ in targets.values()])
            for (name, _), lo, hi in zip(targets.items(), bounds[:-1], bounds[1:]):
                out[name][c] = scores[lo:hi]
    for name, (_, prior_s) in targets.items():
        out[name] = out[name].mask(prior_s.to_numpy(), 0.0)
    return out


def add_genomics(X: dict[str, pd.DataFrame]) -> list[str]:
    """Append carrier columns for the genes with enough carriers among train patients; returns the genes."""
    carriers = genomics.pathogenic_carriers(genomics.load())
    genes = genomics.carried_genes(carriers, X["train"].index)
    for split, Xs in X.items():
        c = carriers.reindex(index=Xs.index, columns=genes, fill_value=False).astype(float)
        X[split] = pd.concat([Xs, c.add_prefix("gene:")], axis=1)
    return genes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--genomics", action="store_true", help="add pathogenic-carrier columns per gene")
    parser.add_argument("--no-year", dest="year", action="store_false", help="leave out the anchor_year column")
    args = parser.parse_args()
    tag = ("_genomics" if args.genomics else "") + ("" if args.year else "_noyear")
    OUT.mkdir(parents=True, exist_ok=True)
    targets = data.load_targets()
    codes = targets["CODE"].tolist()

    tables, anchors, X, prior = {}, {}, {}, {}
    for split in ("train", "val", "test"):
        tables[split], anchors[split] = features.load_split(split)
    vocab = features.fit_vocab(tables["train"])
    for split in ("train", "val", "test"):
        X[split] = features.build_features(tables[split], anchors[split], vocab)
        if not args.year:
            X[split] = X[split].drop(columns="anchor_year")
        prior[split] = features.prior_diagnoses(tables[split], anchors[split], codes)
    Y = {s: features.load_labels(s).loc[anchors[s].index, codes] for s in ("train", "val")}
    if args.genomics:
        print(f"genomics carrier columns: {', '.join(add_genomics(X))}")
    print(f"features: {X['train'].shape[1]} columns; train {len(X['train'])}, val {len(X['val'])}, test {len(X['test'])}")

    chosen = {} if tag else {"prevalence": {}, "age_sex": {}}  # these two ignore the changed columns
    selection = []
    for family, grid in GRIDS.items():
        for params in grid:
            t = time.time()
            score = cv_ap(family, params, X["train"], Y["train"], prior["train"])
            selection.append({"model": family, **params, "cv_map": score})
            print(f"CV {family} {params}: mAP={score:.4f} ({time.time() - t:.0f}s)")
        best = max((r for r in selection if r["model"] == family), key=lambda r: r["cv_map"])
        chosen[family] = {k: v for k, v in best.items() if k in grid[0]}
    pd.DataFrame(selection).to_csv(OUT / f"cv_selection{tag}.csv", index=False)

    per_cond, summary = [], []
    for family, params in chosen.items():
        preds = fit_predict(family, params, X["train"], Y["train"], prior["train"],
                            {"val": (X["val"], prior["val"]), "test": (X["test"], prior["test"])})
        m = metrics.per_condition(Y["val"], preds["val"])
        per_cond.append(m.assign(model=family + tag))
        boot = metrics.bootstrap_macro(Y["val"], preds["val"], seed=SEED)
        lo, hi = boot.quantile(0.025), boot.quantile(0.975)
        summary.append({"model": family + tag, "params": params,
                        "macro_auroc": m["auroc"].mean(), "auroc_lo": lo["macro_auroc"], "auroc_hi": hi["macro_auroc"],
                        "map": m["ap"].mean(), "map_lo": lo["map"], "map_hi": hi["map"]})
        for split in ("val", "test"):
            preds[split].rename_axis("patient_id").to_csv(OUT / f"predictions_{split}_{family}{tag}.csv")

    per_cond = pd.concat(per_cond).rename_axis("CODE").reset_index()
    per_cond = per_cond.merge(targets, on="CODE")
    per_cond.to_csv(OUT / f"val_metrics{tag}.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / f"val_summary{tag}.csv", index=False)

    print("\nval macro metrics (95% patient-bootstrap CI):")
    for r in summary.itertuples():
        print(f"{r.model:10s} AUROC {r.macro_auroc:.3f} [{r.auroc_lo:.3f}, {r.auroc_hi:.3f}]   "
              f"mAP {r.map:.3f} [{r.map_lo:.3f}, {r.map_hi:.3f}]   {r.params}")
    wide = per_cond.pivot(index=["CODE", "DESCRIPTION", "n_pos"], columns="model", values=["auroc", "ap"]).round(3)
    print("\nper condition (val):")
    print(wide.sort_values(("auroc", "gbm" + tag), ascending=False).to_string())
    alarm = per_cond[(per_cond["model"] != "prevalence") & (per_cond["auroc"] > 0.95)]
    print(f"\nleakage alarm, val AUROC > 0.95: {len(alarm)} condition-model pairs")
    if len(alarm):
        print(alarm[["model", "CODE", "DESCRIPTION", "n_pos", "auroc", "ap"]].to_string(index=False))


if __name__ == "__main__":
    main()
