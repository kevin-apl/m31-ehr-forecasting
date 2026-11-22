"""Tests for the timeline tokenizer and the transformer: toy-table unit tests, then checks on the prepared data."""

import pickle

import numpy as np
import pandas as pd
import pytest
import torch

from ehrfc import paths, timeline
from ehrfc.model import GPT, GPTConfig

T = pd.Timestamp


def toy_tables():
    """p1: two visits a month apart (condition, numeric and text labs, medication); p2: nothing recorded."""
    empty = lambda date_col, code_col: pd.DataFrame({"PATIENT": pd.Series(dtype=str), date_col: pd.Series(dtype="M8[ns]"),
                                                     code_col: pd.Series(dtype=str)})
    tables = {n: empty(d, c) for n, (d, c) in timeline.EVENT_TABLES.items()}
    tables["encounters"] = pd.DataFrame({"PATIENT": ["p1", "p1"], "START": [T("2010-01-01 09:00"), T("2010-02-01 10:00")],
                                         "CODE": ["E", "E"]})
    tables["conditions"] = pd.DataFrame({"PATIENT": ["p1", "p1"], "START": [T("2010-01-01 09:00"), T("2010-02-01 10:00")],
                                         "CODE": ["C1", "C2"]})
    tables["medications"] = pd.DataFrame({"PATIENT": ["p1"], "START": [T("2010-02-01 10:00")], "CODE": ["M"]})
    tables["observations"] = pd.DataFrame({
        "PATIENT": ["p1"] * 4, "DATE": [T("2010-01-01 09:00")] * 3 + [T("2010-02-01 10:00")],
        "CODE": ["H", "H", "S", "H"], "VALUE": ["150", "190", "Never smoker", "170"],
        "TYPE": ["numeric", "numeric", "text", "numeric"]})
    patients = pd.DataFrame({"Id": ["p1", "p2"], "BIRTHDATE": [T("1980-06-01"), T("2009-01-01")],
                             "GENDER": ["M", "F"], "RACE": ["white", "black"], "ETHNICITY": ["nonhispanic"] * 2,
                             "MARITAL": pd.Series(["M", pd.NA], dtype="string"), "COUNTY": ["Suffolk County"] * 2})
    return tables, patients


def toy_vocab():
    tables, patients = toy_tables()
    anchors = pd.Series({"p1": T("2010-03-01"), "p2": T("2010-03-01")})
    return timeline.fit_vocab(timeline.events(tables), patients, anchors, min_patients=1), tables, patients, anchors


def names(vocab, ids):
    return [vocab.tokens[i] for i in ids]


def test_encode_orders_days_inserts_gaps_and_bins_values():
    vocab, tables, patients, anchors = toy_vocab()
    tl = timeline.encode(timeline.events(tables), patients, vocab, anchors)["p1"]
    q_of = lambda v: f"Q{np.searchsorted(vocab.bins['observations:H'], v, side='right')}"
    assert names(vocab, tl.tokens) == [
        "encounters:E", "conditions:C1", "observations:H", q_of(150), "observations:H", q_of(190),
        "observations:S=Never smoker",
        "gap:30d", "encounters:E", "conditions:C2", "observations:H", q_of(170), "medications:M"]
    assert tl.day_starts.tolist() == [0, 7]
    assert tl.ages.tolist() == [29] * len(tl.tokens)
    assert names(vocab, tl.cond_tokens) == ["conditions:C1", "conditions:C2"] and tl.cond_first.tolist() == [1, 9]
    assert names(vocab, tl.anchor) == ["gap:7d", "year:2010"]  # 2010-02-01 to 2010-03-01 is 28 days


def test_patient_without_events_gets_anchor_gap_from_birth():
    vocab, tables, patients, anchors = toy_vocab()
    tl = timeline.encode(timeline.events(tables), patients, vocab, anchors)["p2"]
    assert len(tl.tokens) == 0 and names(vocab, tl.anchor) == ["gap:365d", "year:2010"]
    assert names(vocab, tl.demo) == ["sex:F", "race:black", "ethnicity:nonhispanic", "marital:blank",
                                     "county:Suffolk County"]


def test_encode_rejects_events_on_or_after_the_anchor():
    vocab, tables, patients, _ = toy_vocab()
    with pytest.raises(ValueError, match="on or after the anchor"):
        timeline.encode(timeline.events(tables), patients, vocab, pd.Series({"p1": T("2010-02-01"), "p2": T("2010-03-01")}))


def test_unseen_codes_and_values_map_to_unknown_tokens():
    vocab, tables, patients, anchors = toy_vocab()
    tables["conditions"].loc[1, "CODE"] = "NEW"
    tables["observations"].loc[2, "VALUE"] = "Former smoker"
    tl = timeline.encode(timeline.events(tables), patients, vocab, anchors)["p1"]
    toks = names(vocab, tl.tokens)
    assert "conditions:[UNK]" in toks
    assert "observations:S=Former smoker" not in toks and "observations:S" in toks  # known code, unseen value


def test_history_prefix_lists_only_conditions_before_the_window():
    vocab, tables, patients, anchors = toy_vocab()
    tl = timeline.encode(timeline.events(tables), patients, vocab, anchors)["p1"]
    start = timeline.window_start(tl, 3)  # moves to the second day
    assert start == 7
    toks, ages, n_prefix = timeline.assemble(tl, start, len(tl.tokens), vocab, anchor=True)
    assert names(vocab, toks[:n_prefix]) == ["[BOS]", "sex:M", "race:white", "ethnicity:nonhispanic", "marital:M",
                                             "county:Suffolk County", "[HIST]", "conditions:C1", "[TL]"]
    assert names(vocab, toks[-3:]) == ["gap:7d", "year:2010", "[ANCHOR]"]
    assert (ages[:n_prefix] == timeline.NO_AGE).all() and ages[-1] == 29
    toks, _, _ = timeline.assemble(tl, start, len(tl.tokens), vocab, anchor=True, year=False)
    assert names(vocab, toks[-2:]) == ["gap:7d", "[ANCHOR]"]


def tiny_model():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=50, n_ages=timeline.N_AGES, n_labels=3, max_len=32, n_layer=2, n_head=2,
                         d_model=16, dropout=0.0)).eval()


def test_model_is_causal():
    model = tiny_model()
    tokens = torch.randint(1, 50, (1, 20))
    ages = torch.randint(0, 100, (1, 20))
    changed = tokens.clone()
    changed[0, 12] = (changed[0, 12] % 49) + 1
    h1, h2 = model.hidden(tokens, ages), model.hidden(changed, ages)
    assert torch.allclose(h1[:, :12], h2[:, :12], atol=1e-6)
    assert not torch.allclose(h1[:, 12:], h2[:, 12:])


def test_classifier_ignores_right_padding():
    model = tiny_model()
    tokens, ages = torch.randint(1, 50, (1, 10)), torch.randint(0, 100, (1, 10))
    padded = torch.cat([tokens, torch.zeros(1, 5, dtype=torch.long)], 1)
    padded_ages = torch.cat([ages, torch.full((1, 5), timeline.NO_AGE)], 1)
    length = torch.tensor([10])
    a = model.classify(model.hidden(tokens, ages), length)
    b = model.classify(model.hidden(padded, padded_ages), length)
    assert torch.allclose(a, b, atol=1e-6)


# --- checks on the prepared data -------------------------------------------------------------

TL_DIR = paths.PROCESSED_DIR / "timelines"
prepared = pytest.mark.skipif(not (TL_DIR / "test.pkl").exists(), reason="run train_transformer.py prepare first")


def load(name):
    with open(TL_DIR / f"{name}.pkl", "rb") as f:
        return pickle.load(f)


@prepared
def test_pretraining_corpus_excludes_dev_val_and_test_patients():
    splits = pd.read_csv(paths.PATIENT_SPLITS).set_index("Id")["split"]
    dev = set(pd.read_csv(TL_DIR / "dev_ids.csv")["Id"])
    pretrain = set(load("pretrain"))
    assert pretrain <= set(splits.index[splits == "train"]) and not pretrain & dev
    assert set(load("dev_full")) == dev


@prepared
def test_finetune_inputs_cover_every_patient_of_each_split():
    for s in ("train", "val", "test"):
        ids = set(pd.read_csv(paths.SPLITS_DIR / s / "anchors.csv")["Id"])
        tls = load(s)
        assert set(tls) == ids and all(tl.anchor is not None for tl in tls.values())
