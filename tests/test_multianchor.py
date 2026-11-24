"""Checks on the extra-anchor fine-tuning package (scripts/prepare_multianchor.py) and the pieces it relies on."""

import json
import pickle

import numpy as np
import pandas as pd
import pytest
import torch

from ehrfc import paths, timeline
from ehrfc.model import GPT, GPTConfig
from test_timeline import names, toy_vocab

MAIN = paths.PROCESSED_DIR / "timelines"
PKG = paths.PROCESSED_DIR / "timelines_multianchor"


def test_no_year_input_keeps_the_shift_token():
    vocab, tables, patients, anchors = toy_vocab()
    vocab = timeline.Vocab(vocab.tokens + ["shift:1y"], vocab.bins, vocab.years)
    tl = timeline.encode(timeline.events(tables), patients, vocab, anchors)["p1"]
    tl.anchor = np.append(tl.anchor, vocab.id("shift:1y"))
    toks, _, _ = timeline.assemble(tl, 0, len(tl.tokens), vocab, anchor=True, year=False)
    assert names(vocab, toks[-3:]) == ["gap:7d", "shift:1y", "[ANCHOR]"]


def test_grow_vocab_keeps_existing_token_vectors():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=50, n_ages=timeline.N_AGES, n_labels=3, max_len=32, n_layer=2, n_head=2,
                          d_model=16, dropout=0.0)).eval()
    tokens, ages = torch.randint(1, 50, (2, 10)), torch.randint(0, 100, (2, 10))
    before = model.hidden(tokens, ages)
    model.grow_vocab(53)
    assert model.tok.weight.shape == (53, 16) and model.cfg.vocab_size == 53
    assert torch.allclose(model.hidden(tokens, ages), before)
    assert model.lm_logits(before).shape[-1] == 53


built = pytest.mark.skipif(not (PKG / "fit.pkl").exists(), reason="run scripts/prepare_multianchor.py first")


@pytest.fixture(scope="module")
def package():
    with open(PKG / "fit.pkl", "rb") as f:
        tls = pickle.load(f)
    examples = pd.read_csv(PKG / "fit_examples.csv", index_col="example_id", parse_dates=["anchor_date"])
    labels = pd.read_csv(PKG / "fit_labels.csv", index_col="example_id")
    prior = pd.read_csv(PKG / "fit_prior.csv", index_col="example_id")
    return tls, examples, labels, prior


@built
def test_package_vocab_extends_the_main_one():
    main = json.loads((MAIN / "vocab.json").read_text())["tokens"]
    big = json.loads((PKG / "vocab.json").read_text())["tokens"]
    assert big[:len(main)] == main and all(t.startswith("shift:") for t in big[len(main):])


@built
def test_official_anchor_examples_match_the_main_package(package):
    tls, examples, _, _ = package
    with open(MAIN / "train.pkl", "rb") as f:
        main = pickle.load(f)
    for ex in examples.index[examples["shift"] == 0]:
        a, b = tls[ex], main[examples.loc[ex, "patient_id"]]
        assert np.array_equal(a.tokens, b.tokens) and np.array_equal(a.anchor, b.anchor)


@built
def test_shifted_anchors_precede_the_official_one_and_exclude_held_out_patients(package):
    tls, examples, labels, prior = package
    official = pd.read_csv(paths.SPLITS_DIR / "train" / "anchors.csv", parse_dates=["anchor_date"]).set_index("Id")["anchor_date"]
    shifted = examples[examples["shift"] > 0]
    years = (official.loc[shifted["patient_id"]].to_numpy() - shifted["anchor_date"].to_numpy()) / np.timedelta64(1, "D") / 365.25
    assert np.allclose(years, shifted["shift"], atol=0.01)
    held_out = set(pd.read_csv(MAIN / "dev_ids.csv")["Id"]) | set(pd.read_csv(paths.SPLITS_DIR / "val" / "anchors.csv")["Id"])
    assert not set(examples["patient_id"]) & held_out
    assert not (labels.astype(bool) & prior).to_numpy().any()  # a prior diagnosis rules out a label
    shift_tokens = {k: f"shift:{k}y" for k in shifted["shift"].unique()}
    vocab = timeline.Vocab.from_dict(json.loads((PKG / "vocab.json").read_text()))
    for ex, k in shifted["shift"].items():
        assert vocab.tokens[tls[ex].anchor[-1]] == shift_tokens[k]
