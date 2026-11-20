"""Do the cost and dispense columns leak the five-year outcome window? Findings: docs/leakage.md.

1. Reconciliation: fit HEALTHCARE_COVERAGE as a non-negative weighted sum of each patient's row-level
   cost components on the full train/val record, then compare coverage with the prediction from the
   rows a split actually releases: train/val full record, train/val cut at the anchor with the total
   left untouched, and test.
2. Label association: per target, 5-fold CV on train+val, gradient boosting on leak-free anchor
   features (A) vs A + log expenses vs A + log coverage.
3. Confounding: rich pre-anchor history (all pre-anchor condition, medication and procedure codes,
   smoking status) alone and with coverage, pre-anchor payer dollars, or post-anchor payer dollars.
4. Timing: share of payer dollars after the anchor for patients with post-anchor lung cancer.
5. Medication rows spanning the anchor: DISPENSES per month elapsed, train/val vs test.

Run with `uv run python scripts/cost_leakage.py`.
"""

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ehrfc import data

pd.set_option("display.width", 200)
MIN_POSITIVES = 20
LUNG = ["254637007", "424132000", "162573006"]
CONFOUNDING_TARGETS = {"254637007": "NSCLC", "162573006": "Suspected lung ca", "230690007": "Stroke",
                       "88805009": "CHF", "22298006": "MI"}
SMOKING_CODE = "72166-2"
SMOKER_VALUES = ["Former smoker", "Every day smoker", "Some day smoker"]


def section(title):
    print(f"\n== {title} ==")


def before(df, anc, col="START"):
    return df[df[col] < df["PATIENT"].map(anc)]


def after(df, anc, col="START"):
    return df[df[col] >= df["PATIENT"].map(anc)]


def per_patient(values, patients, ids):
    return values.groupby(patients).sum().reindex(ids, fill_value=0)


def cost_components(t, ids, anc=None):
    enc, med, proc, imm = t["encounters"], t["medications"], t["procedures"], t["immunizations"]
    if anc is not None:
        enc, med = before(enc, anc), before(med, anc)
        proc, imm = before(proc, anc, "DATE"), before(imm, anc, "DATE")
    return pd.DataFrame({
        "enc_payer": per_patient(enc["PAYER_COVERAGE"], enc["PATIENT"], ids),
        "enc_patient": per_patient(enc["TOTAL_CLAIM_COST"] - enc["PAYER_COVERAGE"], enc["PATIENT"], ids),
        "med_payer": per_patient(med["PAYER_COVERAGE"], med["PATIENT"], ids),
        "med_payer_x_dispenses": per_patient(med["PAYER_COVERAGE"] * med["DISPENSES"], med["PATIENT"], ids),
        "med_totalcost": per_patient(med["TOTALCOST"], med["PATIENT"], ids),
        "proc_cost": per_patient(proc["BASE_COST"], proc["PATIENT"], ids),
        "imm_cost": per_patient(imm["BASE_COST"], imm["PATIENT"], ids),
    })


def reconciliation(tv, te, anc):
    section("HEALTHCARE_COVERAGE / NNLS prediction from the rows each split releases")
    p, pt = tv["patients"].set_index("Id"), te["patients"].set_index("Id")
    full = cost_components(tv, p.index)
    cov = p["HEALTHCARE_COVERAGE"]
    w = 1 / cov.clip(lower=100)  # weight by 1/target so the fit minimises relative error
    coef, _ = nnls(full.mul(w, axis=0).to_numpy(), cov.mul(w).to_numpy())
    print("weights:", {k: round(float(v), 3) for k, v in zip(full.columns, coef)})
    for label, target, X in (("train/val, full record (fit)", cov, full),
                             ("train/val, rows cut at anchor, total untouched", cov, cost_components(tv, p.index, anc)),
                             ("test, rows released pre-anchor", pt["HEALTHCARE_COVERAGE"], cost_components(te, pt.index))):
        pred = X.to_numpy() @ coef
        r = pd.Series(target.to_numpy() / np.where(pred > 0, pred, np.nan))
        print(f"{label:48s} median={r.median():.2f} IQR=({r.quantile(0.25):.2f}, {r.quantile(0.75):.2f}) "
              f"share>1.5={(r > 1.5).mean():.2f}")


def labels(tv, anc, targets):
    cond = tv["conditions"]
    first = cond.groupby(["PATIENT", "CODE"])["START"].min().reset_index()
    first = first[first["CODE"].isin(targets["CODE"]) & (first["START"] >= first["PATIENT"].map(anc))]
    return pd.crosstab(first["PATIENT"], first["CODE"]).clip(upper=1).reindex(
        index=anc.index, columns=targets["CODE"], fill_value=0)


def anchor_features(tv, anc):
    ids = anc.index
    p, enc = tv["patients"].set_index("Id"), tv["encounters"]
    pre = before(enc, anc)
    recent = pre[pre["START"] >= pre["PATIENT"].map(anc) - pd.DateOffset(years=5)]
    X = pd.DataFrame(index=ids)
    X["age"] = (anc - p["BIRTHDATE"].reindex(ids)).dt.days / 365.25
    X["male"] = (p["GENDER"].reindex(ids) == "M").astype(int)
    X["log_pre_cost"] = np.log1p(per_patient(pre["TOTAL_CLAIM_COST"], pre["PATIENT"], ids))
    X["n_pre_enc"] = pre.groupby("PATIENT").size().reindex(ids, fill_value=0)
    X["n_pre_enc_5y"] = recent.groupby("PATIENT").size().reindex(ids, fill_value=0)
    return X


def rich_features(tv, anc, X):
    ids = anc.index

    def codes(df, prefix):
        return pd.crosstab(df["PATIENT"], prefix + df["CODE"].astype(str)).clip(upper=1).reindex(ids, fill_value=0)

    rich = X.join(codes(before(tv["conditions"], anc), "c_")).join(codes(before(tv["medications"], anc), "m_"))
    rich = rich.join(codes(before(tv["procedures"], anc, "DATE"), "p_"))
    obs = before(tv["observations"], anc, "DATE")
    smoking = obs[obs["CODE"] == SMOKING_CODE].sort_values("DATE").groupby("PATIENT")["VALUE"].last()
    rich["ever_smoker"] = smoking.reindex(ids).isin(SMOKER_VALUES).astype(int)
    return rich


def payer_dollars(enc, med, ids):
    return per_patient(enc["PAYER_COVERAGE"], enc["PATIENT"], ids).add(
        per_patient(med["PAYER_COVERAGE"], med["PATIENT"], ids), fill_value=0)


def cv_scores(F, y):
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(F, y):
        model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, random_state=0)
        oof[te] = model.fit(F.iloc[tr], y[tr]).predict_proba(F.iloc[te])[:, 1]
    return roc_auc_score(y, oof), average_precision_score(y, oof)


def label_association(X, leak, Y, targets):
    section(f"per-target 5-fold CV AUROC/AP on train+val (targets with >= {MIN_POSITIVES} positives)")
    variants = {"A": X, "A+exp": X.join(leak[["log_exp"]]), "A+cov": X.join(leak[["log_cov"]])}
    rows = []
    for code in targets["CODE"]:
        y = Y[code].to_numpy()
        if y.sum() < MIN_POSITIVES:
            continue
        row = {"CODE": code, "pos": int(y.sum())}
        for name, F in variants.items():
            row[f"auc_{name}"], row[f"ap_{name}"] = cv_scores(F, y)
        rows.append(row)
    r = pd.DataFrame(rows).set_index("CODE")
    r["dAP_cov"] = r["ap_A+cov"] - r["ap_A"]
    r.insert(0, "DESCRIPTION", targets.set_index("CODE")["DESCRIPTION"].str.slice(0, 34).reindex(r.index))
    print(r.sort_values("dAP_cov", ascending=False).round(3).to_string())
    for name in variants:
        print(f"{name:6s} macro AUROC={r[f'auc_{name}'].mean():.3f} mAP={r[f'ap_{name}'].mean():.3f}")


def confounding(tv, anc, rich, leak, Y):
    section("does coverage add beyond rich pre-anchor history? AUROC/AP, 5-fold CV")
    ids = anc.index
    enc, med = tv["encounters"], tv["medications"]
    extra = {"+coverage": leak["log_cov"],
             "+payer$ pre-anchor": np.log1p(payer_dollars(before(enc, anc), before(med, anc), ids)),
             "+payer$ post-anchor": np.log1p(payer_dollars(after(enc, anc), after(med, anc), ids))}
    print(f"rich pre-anchor features: {rich.shape[1]}")
    for code, name in CONFOUNDING_TARGETS.items():
        y = Y[code].to_numpy()
        scores = {"rich": cv_scores(rich, y)}
        for label, values in extra.items():
            scores[label] = cv_scores(rich.assign(extra=values), y)
        print(f"{name:18s} pos={y.sum():3d} " + "  ".join(f"{k}={a:.3f}/{b:.3f}" for k, (a, b) in scores.items()))

    section("timing: payer dollars before and after the anchor")
    pre_d = payer_dollars(before(enc, anc), before(med, anc), ids)
    post_d = payer_dollars(after(enc, anc), after(med, anc), ids)
    share = post_d / (pre_d + post_d)
    lung = Y[LUNG].max(axis=1).astype(bool)
    for label, m in (("lung cancer dx after anchor", lung), ("everyone else", ~lung)):
        print(f"{label:28s} n={m.sum():4d} median post-anchor share={share[m].median():.2f} "
              f"median payer $ post={post_d[m].median():,.0f} pre={pre_d[m].median():,.0f}")
    cov = np.expm1(leak["log_cov"])
    print(f"coverage > $100k: {int((cov > 1e5).sum())} patients, {int((lung & (cov > 1e5)).sum())} with post-anchor lung cancer; "
          f"coverage <= $100k: {int((cov <= 1e5).sum())} patients, {int((lung & (cov <= 1e5)).sum())} with post-anchor lung cancer")


def months_between(start, end):
    return (end - start).dt.days / 30.44


def spanning_dispenses(tv, te, anc, anc_te):
    section("medication dispensing rate per drug (train/val rows with START and STOP, >= 2 months)")
    m, mt = tv["medications"], te["medications"]
    closed = m[m["STOP"].notna()].assign(months=lambda d: months_between(d["START"], d["STOP"]))
    closed = closed[closed["months"] >= 2]
    closed = closed.assign(rate=closed["DISPENSES"] / closed["months"])
    stats = closed.groupby("CODE")["rate"].agg(median="median", p10=lambda s: s.quantile(0.1),
                                               p90=lambda s: s.quantile(0.9), rows="size")
    common = stats[stats["rows"] >= 20]
    spread = common["p90"] / common["p10"]
    print(f"drugs with >= 20 rows: {len(common)}; median rate per drug ranges {common['median'].min():.2f} to "
          f"{common['median'].max():.2f}/month; within-drug p90/p10 median {spread.median():.2f}, "
          f"<= 1.2 for {(spread <= 1.2).mean():.0%} of drugs")
    desc = m.drop_duplicates("CODE").set_index("CODE")["DESCRIPTION"]
    mtx = stats[desc.reindex(stats.index).str.contains("Methotrexate", na=False)]
    print("methotrexate:", mtx.round(2).to_dict("records"))

    section("DISPENSES / (drug's own rate x months elapsed); about 1 when nothing after the anchor is counted")
    rate = stats["median"]
    a = m["PATIENT"].map(anc)

    def ratio(rows, end):
        known = rows["CODE"].isin(rate.index)
        rows, end = rows[known], end[known]
        expected = rows["CODE"].map(rate) * months_between(rows["START"], end).clip(lower=1)
        return rows["DISPENSES"] / expected

    ended = m[(m["START"] < a) & (m["STOP"] < a)]
    span = m[(m["START"] < a) & (m["STOP"] >= a)]
    never = m[m["STOP"].isna() & (m["START"] < a)]
    test_closed, test_open = mt[mt["STOP"].notna()], mt[mt["STOP"].isna()]
    for label, rows, r in (
        ("train/val rows ending before anchor, to own STOP", ended, ratio(ended, ended["STOP"])),
        ("train/val rows spanning the anchor, to anchor", span, ratio(span, span["PATIENT"].map(anc))),
        ("train/val never-stopped rows, to anchor", never, ratio(never, never["PATIENT"].map(anc))),
        ("test closed rows, to own STOP", test_closed, ratio(test_closed, test_closed["STOP"])),
        ("test STOP-blank rows, to anchor", test_open, ratio(test_open, test_open["PATIENT"].map(anc_te))),
    ):
        print(f"{label:50s} rows={len(r):6d} of {len(rows):6d} median={r.median():.2f} "
              f"share>1.5={(r > 1.5).mean():.2f}")


def main():
    tables = ["patients", "encounters", "medications", "conditions", "procedures", "immunizations", "observations"]
    tv = {n: data.load_table(n, "train_val") for n in tables}
    te = {n: data.load_table(n, "test") for n in ["patients", "encounters", "medications", "procedures", "immunizations"]}
    targets = data.load_targets()
    anc = data.compute_anchors(tv["encounters"]).dt.normalize()
    anc_te = data.load_test_anchors().set_index("Id")["anchor_date"]
    p = tv["patients"].set_index("Id")

    reconciliation(tv, te, anc)
    Y = labels(tv, anc, targets)
    X = anchor_features(tv, anc)
    leak = pd.DataFrame({"log_exp": np.log1p(p["HEALTHCARE_EXPENSES"].reindex(anc.index)),
                         "log_cov": np.log1p(p["HEALTHCARE_COVERAGE"].reindex(anc.index))})
    label_association(X, leak, Y, targets)
    confounding(tv, anc, rich_features(tv, anc, X), leak, Y)
    spanning_dispenses(tv, te, anc, anc_te)


if __name__ == "__main__":
    main()
