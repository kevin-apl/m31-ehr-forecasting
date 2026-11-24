"""Genomics EDA: the variant panel, which pathogenic variants patients carry, who has genomics at all, and
whether carrying a variant is associated with a new target diagnosis (recurrent rectal polyp in particular).

Run with `uv run python scripts/eda_genomics.py > outputs/eda/genomics_report.txt`. Findings are summarised
in docs/genomics.md. Needs data/splits/ (scripts/build_splits.py); the last section also uses the val
predictions in outputs/ when they exist.
"""

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, fisher_exact, mannwhitneyu
from sklearn.metrics import average_precision_score

from ehrfc import data, features, paths

pd.set_option("display.width", 200)

PATHOGENIC = ["Pathogenic", "Likely Pathogenic"]
STROKE, RECTAL_POLYP, COLON_POLYP = "230690007", "713197008", "68496003"
CARDIOVASCULAR = {"stroke": STROKE, "MI": "22298006", "CHF": "88805009", "CHD": "53741008", "AF": "49436004"}
COLORECTAL_GENES = ["APC", "MLH1", "MSH2", "MSH6", "PMS2", "MUTYH", "EPCAM", "SMAD4", "BMPR1A", "STK11", "POLE", "POLD1"]
TRANSFORMER = "+".join(f"transformer/pretrained_map_s{i}" for i in range(5))


def section(title: str) -> None:
    print(f"\n== {title} ==")


def load_genomics() -> pd.DataFrame:
    """One row per variant site and chromosome copy (FS1/FS2), for every patient in the manifest."""
    manifest = pd.read_csv(paths.GENOMICS_DIR / "manifest.csv")
    parts = [pd.read_csv(paths.GENOMICS_DIR / r.released_as).assign(patient_id=r.patient_id, split=r.split)
             for r in manifest.itertuples()]
    g = pd.concat(parts, ignore_index=True)
    g["VARIANT"] = g["VARIANT"].astype(bool)
    return g


def panel(g):
    section("variant panel")
    print(f"patients={g['patient_id'].nunique()} by split={g.drop_duplicates('patient_id')['split'].value_counts().to_dict()}")
    sets = g.groupby("patient_id")["INDEX"].apply(frozenset)
    sites = g.drop_duplicates("INDEX_PREFIX")
    print(f"distinct panels={sets.nunique()}; sites={len(sites)}; rows per patient={len(g) // g['patient_id'].nunique()} "
          f"(two copies per site); genes={sites['GENE'].nunique()}")
    print("sites by clinical significance:", sites["CLINICAL_SIGNIFICANCE"].value_counts().to_dict())
    print("genes:", ", ".join(sorted(sites["GENE"].unique())))
    present = [x for x in COLORECTAL_GENES if sites["GENE"].str.contains(rf"\b{x}\b").any()]
    print(f"colorectal cancer / polyposis genes on the panel: {present or 'none'} (checked {', '.join(COLORECTAL_GENES)})")


def genotypes(g) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Variant allele count per patient and site (0, 1 or 2), and the site annotations."""
    geno = g.groupby(["patient_id", "INDEX_PREFIX"])["VARIANT"].sum().unstack().astype(int)
    sites = g.drop_duplicates("INDEX_PREFIX").set_index("INDEX_PREFIX")[["GENE", "CLINICAL_SIGNIFICANCE"]]
    return geno, sites


def pathogenic_carriers(geno, sites) -> pd.DataFrame:
    section("genes with pathogenic / likely pathogenic variants, by carrier frequency (all patients with genomics)")
    p_sites = sites.index[sites["CLINICAL_SIGNIFICANCE"].isin(PATHOGENIC)]
    gene = sites.loc[p_sites, "GENE"]
    carrier = (geno[p_sites] > 0).T.groupby(gene).any().T
    homozygous = (geno[p_sites] == 2).T.groupby(gene).any().T
    n = len(geno)
    t = pd.DataFrame({"carriers": carrier.sum(), "share": carrier.mean(), "homozygous": homozygous.sum(),
                      "pathogenic_sites": gene.value_counts()}).sort_values(["carriers", "pathogenic_sites"], ascending=False)
    print(t.to_string(formatters={"share": "{:.1%}".format}))
    print(f"{(t['carriers'] > 0).sum()} of {len(t)} genes with a pathogenic site have any carrier among {n} patients; "
          f"carried genes per patient: {carrier.sum(axis=1).value_counts().sort_index().to_dict()}")
    return carrier.loc[:, t.index[t["carriers"] > 0]]


def clinical(split: str) -> pd.DataFrame:
    """Age at anchor, sex, prior target diagnoses and (train/val) labels, one row per patient."""
    tables, anchors = features.load_split(split)
    codes = data.load_targets()["CODE"].astype(str).tolist()
    pat = tables["patients"].set_index("Id").loc[anchors.index]
    prior = features.prior_diagnoses(tables, anchors, codes)
    prior.columns = prior.columns.astype(str)
    out = pd.DataFrame({"split": split, "age": (anchors - pd.to_datetime(pat["BIRTHDATE"])).dt.days / 365.25,
                        "male": pat["GENDER"].eq("M")}).join(prior.add_prefix("prior_"))
    if split != "test":
        out = out.join(features.load_labels(split).loc[anchors.index, codes].astype(bool).add_prefix("y_"))
    return out


def coverage(d):
    section("who has genomics (train+val; 'ever' = prior diagnosis or new in the window, i.e. by the end of the record)")
    for k, c in CARDIOVASCULAR.items():
        d[f"ever_{k}"] = d[f"prior_{c}"] | d[f"y_{c}"]
    print(f"with genomics {d['has_genomics'].sum()} of {len(d)}")
    cols = ["age", "male"] + [f"ever_{k}" for k in CARDIOVASCULAR]
    print(d.groupby("has_genomics")[cols].mean().round(3).to_string())


def fisher(sub, outcome, gene) -> dict:
    t = pd.crosstab(sub[gene], sub[outcome]).reindex(index=[False, True], columns=[False, True], fill_value=0)
    odds, p = fisher_exact(t.values)
    return {"n": len(sub), "positives": int(sub[outcome].sum()), "carriers": int(sub[gene].sum()),
            "rate_carriers": t.loc[True, True] / max(t.loc[True].sum(), 1),
            "rate_others": t.loc[False, True] / max(t.loc[False].sum(), 1), "odds_ratio": odds, "p": p}


def associations(gd, carrier, names):
    section("carrier x new diagnosis in the window, at-risk patients with genomics (train+val), Fisher exact, BH FDR")
    rows = []
    for c in names.index:
        risk = ~gd[f"prior_{c}"]
        if gd.loc[risk, f"y_{c}"].sum() < 3:
            continue
        for gene in carrier.columns:
            if min(gd.loc[risk, gene].sum(), (~gd.loc[risk, gene]).sum()) >= 5:
                rows.append({"condition": names[c][:36], "gene": gene, **fisher(gd[risk], f"y_{c}", gene)})
    r = pd.DataFrame(rows)
    r["q"] = false_discovery_control(r["p"])
    print(f"{len(r)} tests; q < 0.05: {(r['q'] < 0.05).sum()}")
    print(r.sort_values("p").head(12).to_string(index=False, float_format="{:.3g}".format))


def rectal_polyp(gd, carrier, geno, sites):
    section("recurrent rectal polyp and colon polyp, patients with genomics (train+val)")
    gd["ever_rectal_polyp"] = gd[f"prior_{RECTAL_POLYP}"] | gd[f"y_{RECTAL_POLYP}"]
    gd["ever_colon_polyp"] = gd[f"prior_{COLON_POLYP}"] | gd[f"y_{COLON_POLYP}"]
    risk = ~gd[f"prior_{RECTAL_POLYP}"]
    print(f"recurrent rectal polyp: new in window {int(gd[f'y_{RECTAL_POLYP}'].sum())} of {risk.sum()} at risk; "
          f"ever {int(gd['ever_rectal_polyp'].sum())}; ever colon polyp {int(gd['ever_colon_polyp'].sum())}")
    everyone = pd.Series(True, index=gd.index)
    for outcome, mask in (("new rectal polyp in window (at risk)", risk), ("ever_rectal_polyp", everyone),
                          ("ever_colon_polyp", everyone)):
        col = f"y_{RECTAL_POLYP}" if outcome.startswith("new") else outcome
        r = pd.DataFrame([{"gene": gene, **fisher(gd[mask], col, gene)} for gene in carrier.columns])
        r["q"] = false_discovery_control(r["p"])
        print(f"\n{outcome}: pathogenic carrier genes, smallest p {r['p'].min():.3g}, smallest q {r['q'].min():.3g}")
        print(r.sort_values("p").head(4).to_string(index=False, float_format="{:.3g}".format))
    # every site that varies, as an additive genotype, against the lifetime outcome
    x = geno.loc[gd.index]
    rows = [{"site": s, "gene": sites.loc[s, "GENE"], "significance": sites.loc[s, "CLINICAL_SIGNIFICANCE"],
             "p": mannwhitneyu(x.loc[gd["ever_rectal_polyp"], s], x.loc[~gd["ever_rectal_polyp"], s]).pvalue}
            for s in x.columns if x[s].nunique() > 1]
    r = pd.DataFrame(rows)
    r["q"] = false_discovery_control(r["p"])
    print(f"\nall {len(r)} varying sites vs ever_rectal_polyp (Mann-Whitney on allele count): "
          f"smallest p {r['p'].min():.3g}, smallest q {r['q'].min():.3g}")
    print(r.sort_values("p").head(5).to_string(index=False, float_format="{:.3g}".format))


def stroke(gd, carrier, test):
    section("stroke by carrier status (train+val, patients with genomics)")
    gd["any_carrier"] = carrier.reindex(gd.index).any(axis=1)
    status = np.select([gd[f"prior_{STROKE}"], gd[f"y_{STROKE}"]], ["prior", "new in window"], "none by end of record")
    print(pd.crosstab(gd["any_carrier"], pd.Series(status, index=gd.index, name="stroke"), margins=True).to_string())
    for gene in carrier.columns:
        c = gd[gene]
        print(f"  {gene:5s} carriers {int(c.sum()):3d}: prior {gd.loc[c, f'prior_{STROKE}'].mean():.0%}, "
              f"new in window {gd.loc[c, f'y_{STROKE}'].mean():.0%}, none {(~gd.loc[c, 'ever_stroke']).mean():.0%}")
    section("test release (no labels): genomics coverage, carriers, and stroke before the anchor")
    test["has_genomics"] = test.index.isin(carrier.index)
    test["any_carrier"] = carrier.reindex(test.index, fill_value=False).any(axis=1)
    print(test.groupby(["has_genomics", "any_carrier"]).agg(patients=("age", "size"), age=("age", "mean"),
                                                            prior_stroke=(f"prior_{STROKE}", "mean")).round(3).to_string())
    print("train+val for comparison:")
    print(gd.groupby("any_carrier").agg(patients=("age", "size"), prior_stroke=(f"prior_{STROKE}", "mean")).round(3).to_string())


def stroke_ap_on_val(carrier):
    section("val stroke AP if at-risk carriers were predicted 1 (what a model using genomics could exploit)")
    _, anchors = features.load_split("val")
    prior = features.prior_diagnoses(*features.load_split("val"), [STROKE])[STROKE]
    y = features.load_labels("val").loc[anchors.index, STROKE]
    risk = ~prior
    carriers = pd.Series(anchors.index.isin(carrier.index[carrier.any(axis=1)]), index=anchors.index) & risk
    print(f"val at risk {risk.sum()}, positives {int(y[risk].sum())}; at-risk carriers {carriers.sum()}, "
          f"positive {int(y[carriers].sum())}")
    for name, spec in (("transformer 5-seed", TRANSFORMER), ("gbm", "baseline:gbm")):
        paths_ = [paths.REPO_ROOT / "outputs" / ("baseline/predictions_val_gbm.csv" if s.startswith("baseline")
                                                 else f"{s}/predictions_val.csv") for s in spec.split("+")]
        if not all(p.exists() for p in paths_):
            print(f"  {name}: predictions not found, skipped")
            continue
        p = sum(pd.read_csv(f, index_col="patient_id")[STROKE] for f in paths_) / len(paths_)
        p = p.loc[anchors.index]
        print(f"  {name:18s} AP {average_precision_score(y[risk], p[risk]):.3f} -> "
              f"{average_precision_score(y[risk], p[risk].where(~carriers[risk], 1.0)):.3f}; "
              f"carriers' mean predicted p {p[carriers].mean():.2f}")


def main():
    g = load_genomics()
    panel(g)
    geno, sites = genotypes(g)
    carrier = pathogenic_carriers(geno, sites)

    targets = data.load_targets()
    names = targets.set_index(targets["CODE"].astype(str))["DESCRIPTION"]
    d = pd.concat([clinical("train"), clinical("val")])
    d["has_genomics"] = d.index.isin(geno.index)
    coverage(d)
    gd = d[d["has_genomics"]].join(carrier)
    associations(gd, carrier, names)
    rectal_polyp(gd, carrier, geno, sites)
    stroke(gd, carrier, clinical("test"))
    stroke_ap_on_val(carrier)


if __name__ == "__main__":
    main()
