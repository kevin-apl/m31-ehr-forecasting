"""Checks on carrier status (ehrfc.genomics) and the genomics fine-tuning package (scripts/prepare_genomics.py)."""

import json
import pickle
import sys

import numpy as np
import pandas as pd
import pytest

from ehrfc import genomics, paths, timeline

MAIN = paths.PROCESSED_DIR / "timelines"
PKG = paths.PROCESSED_DIR / "timelines_genomics"


def test_carrier_needs_a_variant_allele_at_a_pathogenic_site():
    g = pd.DataFrame({
        "patient_id": ["a", "a", "b", "b", "c", "c"],
        "GENE": ["APOE", "APOE", "APOE", "HFE", "HFE", "HFE"],
        "CLINICAL_SIGNIFICANCE": ["Pathogenic", "Benign", "Benign", "Likely Pathogenic", "Pathogenic", "Pathogenic"],
        "VARIANT": [False, True, True, True, False, True],  # c carries on its second copy only
    })
    c = genomics.pathogenic_carriers(g)
    assert c.loc["a"].tolist() == [False, False]
    assert c.loc["b"].tolist() == [False, True]
    assert c.loc["c"].tolist() == [False, True]
    assert genomics.carried_genes(c, ["a", "b", "c"], min_carriers=2) == ["HFE"]


built = pytest.mark.skipif(not (PKG / "train.pkl").exists(), reason="run scripts/prepare_genomics.py first")


@pytest.fixture(scope="module")
def vocabs():
    main = timeline.Vocab.from_dict(json.loads((MAIN / "vocab.json").read_text()))
    return main, timeline.Vocab.from_dict(json.loads((PKG / "vocab.json").read_text()))


@built
def test_package_vocab_appends_gene_tokens(vocabs):
    main, big = vocabs
    assert big.tokens[:len(main)] == main.tokens and all(t.startswith("gene:") for t in big.tokens[len(main):])


@built
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_only_carriers_gain_tokens_and_nothing_else_changes(vocabs, split):
    main, big = vocabs
    with open(MAIN / f"{split}.pkl", "rb") as f:
        before = pickle.load(f)
    with open(PKG / f"{split}.pkl", "rb") as f:
        after = pickle.load(f)
    carriers = pd.read_csv(PKG / "carriers.csv", index_col="patient_id").astype(bool)
    assert set(before) == set(after)
    n_gained = 0
    for pid, a in after.items():
        b = before[pid]
        for field in ("tokens", "ages", "day_starts", "cond_tokens", "cond_first", "anchor"):
            assert np.array_equal(getattr(a, field), getattr(b, field)), field
        assert a.anchor_age == b.anchor_age
        assert np.array_equal(a.demo[:len(b.demo)], b.demo)
        genes = carriers.columns[carriers.loc[pid]] if pid in carriers.index else []
        assert [big.tokens[t] for t in a.demo[len(b.demo):]] == [f"gene:{g}" for g in genes]
        n_gained += len(genes) > 0
    assert n_gained > 0


@built
def test_genomics_inputs_fit_the_context(vocabs):
    sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))
    from train_transformer import anchor_inputs
    _, big = vocabs
    with open(PKG / "train.pkl", "rb") as f:
        tls = pickle.load(f)
    assert max(len(anchor_inputs(tl, big, 1024, 64, True)[0]) for tl in tls.values()) <= 1024
