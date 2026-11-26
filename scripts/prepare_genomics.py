"""Genomics for the transformer: a `gene:<GENE>` token for each gene a patient carries a pathogenic variant in.

    uv run python scripts/prepare_genomics.py                 # -> data/processed/timelines_genomics/
    uv run python scripts/train_transformer.py finetune --init pretrained --data timelines_genomics

The tokens go after the demographic tokens, in alphabetical order, for train, val and test alike; patients
without a genomics file, or who carry nothing, get none, so their inputs are identical to the main package.
A gene gets a token if at least genomics.MIN_CARRIERS fit patients carry it. The vocabulary is the main one
with the gene tokens appended, so every other id is unchanged and the pretrained checkpoint still applies.
Dev patients are the main package's.

Carrier status encodes stroke (docs/genomics.md): every carrier has a stroke by the end of the record. Models
fit on this package are scored with and without stroke and kept apart from the genomics-free ones.
"""

import json
import pickle

import numpy as np
import pandas as pd

from ehrfc import data, features, genomics, paths, timeline

MAIN = paths.PROCESSED_DIR / "timelines"
OUT = paths.PROCESSED_DIR / "timelines_genomics"
STROKE = "230690007"


def main():
    vocab = timeline.Vocab.from_dict(json.loads((MAIN / "vocab.json").read_text()))
    dev_ids = pd.Index(pd.read_csv(MAIN / "dev_ids.csv")["Id"])
    carriers = genomics.pathogenic_carriers(genomics.load())
    fit_ids = features.load_split("train")[1].index.difference(dev_ids)
    genes = genomics.carried_genes(carriers, fit_ids)
    vocab = timeline.Vocab(vocab.tokens + [f"gene:{g}" for g in genes], vocab.bins, vocab.years)
    carriers = carriers[genes]
    print(f"gene tokens for {len(genes)} genes with >= {genomics.MIN_CARRIERS} fit carriers: {', '.join(genes)}")

    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        with open(MAIN / f"{split}.pkl", "rb") as f:
            tls = pickle.load(f)
        c = carriers.reindex(pd.Index(list(tls)), fill_value=False)
        for pid, tl in tls.items():
            extra = [vocab.id(f"gene:{g}") for g in genes if c.at[pid, g]]
            tl.demo = np.concatenate([tl.demo, extra]).astype("int32")
        with open(OUT / f"{split}.pkl", "wb") as f:
            pickle.dump(tls, f, protocol=pickle.HIGHEST_PROTOCOL)
        has_file = c.index.isin(carriers.index)
        print(f"{split:5s} {len(tls):5d} patients: {has_file.sum()} with genomics, {c.any(axis=1).sum()} carry a gene; "
              f"carriers per gene {c.sum().to_dict()}")
        if split != "test":
            y = features.load_labels(split).loc[c.index, STROKE].astype(bool)
            carrier = c.any(axis=1).to_numpy()
            print(f"      new stroke in the window: carriers {y[carrier].mean():.1%} of {carrier.sum()}, "
                  f"others {y[~carrier].mean():.1%} of {(~carrier).sum()}")
    (OUT / "vocab.json").write_text(json.dumps(vocab.to_dict()))
    carriers.astype("int8").rename_axis("patient_id").to_csv(OUT / "carriers.csv")
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
