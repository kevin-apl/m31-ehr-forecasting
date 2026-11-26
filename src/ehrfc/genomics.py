"""Germline genomics: the variant files of the patients who have one, and which genes they carry a pathogenic
variant in. Carrier status encodes stroke (docs/genomics.md), so models that use it are kept separate."""

import pandas as pd

from ehrfc import paths

PATHOGENIC = ["Pathogenic", "Likely Pathogenic"]
MIN_CARRIERS = 5  # a gene gets a feature only with this many carriers among the patients it is fit on


def load() -> pd.DataFrame:
    """One row per variant site and chromosome copy (FS1/FS2), for every patient in the manifest."""
    manifest = pd.read_csv(paths.GENOMICS_DIR / "manifest.csv")
    parts = [pd.read_csv(paths.GENOMICS_DIR / r.released_as).assign(patient_id=r.patient_id, split=r.split)
             for r in manifest.itertuples()]
    g = pd.concat(parts, ignore_index=True)
    g["VARIANT"] = g["VARIANT"].astype(bool)
    return g


def pathogenic_carriers(g: pd.DataFrame) -> pd.DataFrame:
    """Patient x gene: True if either copy carries the variant allele at any pathogenic site of that gene."""
    p = g[g["CLINICAL_SIGNIFICANCE"].isin(PATHOGENIC)]
    return p.groupby(["patient_id", "GENE"])["VARIANT"].any().unstack(fill_value=False).astype(bool)


def carried_genes(carriers: pd.DataFrame, ids, min_carriers: int = MIN_CARRIERS) -> list[str]:
    """Genes with at least `min_carriers` carriers among `ids`, in alphabetical order."""
    n = carriers.loc[carriers.index.intersection(ids)].sum()
    return sorted(n.index[n >= min_carriers])
