"""Decoder-only transformer: next-event pretraining, then multi-label fine-tuning for the 40 targets.

    uv run python scripts/train_transformer.py prepare      # tokenize -> data/processed/timelines/
    uv run python scripts/train_transformer.py pretrain     # -> checkpoints/pretrain.pt
    uv run python scripts/train_transformer.py finetune --init pretrained   # or --init scratch

Run `scripts/build_splits.py` first. Like the baseline, val is only scored: 10% of train patients are
held out as a dev set for early stopping in both stages, and they are left out of pretraining entirely.

Pretraining uses the full raw timelines of the other train patients, including the years after their
anchor (train data, and the stretch where the target diagnoses start). Fine-tuning and all scoring use
data/splits, which is cut at the anchor. The vocabulary and lab deciles are fitted on the pretraining
corpus only. Targets diagnosed before the anchor are left out of the loss and predicted as 0.

Training is logged to wandb (`--wandb online` after `wandb login`; offline runs can be uploaded later
with `wandb sync`).
"""

import argparse
import json
import math
import os
import pickle
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import wandb

from ehrfc import data, features, metrics, paths, timeline
from ehrfc.model import GPT, GPTConfig, device

TL_DIR = paths.PROCESSED_DIR / "timelines"
CKPT_DIR = paths.REPO_ROOT / "checkpoints"
OUT = paths.REPO_ROOT / "outputs" / "transformer"
SEED = 0
DEV_FRACTION = 0.1
WANDB_PROJECT = "m31-ehr-forecasting"


# --- prepare --------------------------------------------------------------------------------

def prepare(args):
    TL_DIR.mkdir(parents=True, exist_ok=True)
    assignment = data.load_splits().set_index("Id")["split"]
    train_ids = assignment.index[assignment == "train"]
    dev_ids = pd.Index(np.random.default_rng(SEED).choice(train_ids, round(DEV_FRACTION * len(train_ids)),
                                                          replace=False)).sort_values()
    fit_ids = train_ids.difference(dev_ids)

    t = time.time()
    raw = {n: data.load_table(n, "train_val") for n in [*timeline.EVENT_TABLES, "patients"]}
    raw = {n: df[df["Id" if n == "patients" else "PATIENT"].isin(train_ids)] for n, df in raw.items()}
    full = timeline.events(raw)
    print(f"raw train timelines: {len(full)} events ({time.time() - t:.0f}s)")

    split = {s: features.load_split(s) for s in ("train", "val", "test")}
    patients = raw["patients"].set_index("Id")
    fit_full = full[full["PATIENT"].isin(fit_ids)]
    vocab = timeline.fit_vocab(fit_full, patients.loc[fit_ids].reset_index(), split["train"][1].loc[fit_ids])
    print(f"vocab: {len(vocab)} tokens, {len(vocab.bins)} numeric observation codes with deciles")

    encoded = {
        "pretrain": timeline.encode(fit_full, patients.loc[fit_ids].reset_index(), vocab),
        "dev_full": timeline.encode(full[full["PATIENT"].isin(dev_ids)], patients.loc[dev_ids].reset_index(), vocab),
    }
    for s, (tables, anchors) in split.items():
        encoded[s] = timeline.encode(timeline.events(tables), tables["patients"], vocab, anchors)
    for name, tls in encoded.items():
        n = np.array([len(tl.tokens) for tl in tls.values()])
        print(f"{name:9s} {len(tls):5d} patients, {n.sum():9d} tokens, median {np.median(n):.0f}, "
              f"p95 {np.percentile(n, 95):.0f}, max {n.max()}")
        with open(TL_DIR / f"{name}.pkl", "wb") as f:
            pickle.dump(tls, f, protocol=pickle.HIGHEST_PROTOCOL)
    (TL_DIR / "vocab.json").write_text(json.dumps(vocab.to_dict()))
    pd.Series(dev_ids, name="Id").to_csv(TL_DIR / "dev_ids.csv", index=False)
    print(f"written to {TL_DIR}")


def load_prepared(*names: str) -> tuple[timeline.Vocab, list[dict], pd.Index]:
    vocab = timeline.Vocab.from_dict(json.loads((TL_DIR / "vocab.json").read_text()))
    tls = []
    for name in names:
        with open(TL_DIR / f"{name}.pkl", "rb") as f:
            tls.append(pickle.load(f))
    dev_ids = pd.Index(pd.read_csv(TL_DIR / "dev_ids.csv")["Id"])
    return vocab, tls, dev_ids


# --- batching -------------------------------------------------------------------------------

def lm_windows(tls, vocab, max_len, max_cond, rng=None) -> list[tuple]:
    """Timeline windows that fit the context: random starts (training) or consecutive (evaluation)."""
    budget = max_len - timeline.prefix_len(max_cond)
    out = []
    for tl in tls:
        L = len(tl.tokens)
        n = math.ceil(L / budget)
        starts = rng.integers(0, max(L - budget, 0) + 1, n) if rng is not None else np.arange(n) * budget
        for s in starts:
            s = timeline.window_start(tl, int(s))
            if s < L:
                out.append(timeline.assemble(tl, s, min(s + budget, L), vocab, max_cond))
    return out


def anchor_inputs(tl, vocab, max_len, max_cond, year) -> tuple:
    """The most recent history that fits, followed by the anchor suffix."""
    budget = max_len - timeline.prefix_len(max_cond) - 3
    L = len(tl.tokens)
    return timeline.assemble(tl, timeline.window_start(tl, max(0, L - budget)), L, vocab, max_cond,
                             anchor=True, year=year)


def pad(items, dev) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([len(t) for t, _, _ in items])
    tokens = torch.full((len(items), int(lengths.max())), timeline.PAD, dtype=torch.long)
    ages = torch.full_like(tokens, timeline.NO_AGE)
    for i, (t, a, _) in enumerate(items):
        tokens[i, :len(t)], ages[i, :len(a)] = torch.from_numpy(t), torch.from_numpy(a)
    return tokens.to(dev), ages.to(dev), lengths.to(dev)


def lm_loss(model, items, dev) -> tuple[torch.Tensor, int]:
    """Mean next-token cross-entropy over timeline targets (prefix tokens and padding are not predicted)."""
    tokens, ages, _ = pad(items, dev)
    n_prefix = torch.tensor([p for _, _, p in items], device=dev)
    target = tokens[:, 1:]
    keep = (target != timeline.PAD) & (torch.arange(target.shape[1], device=dev)[None] + 1 >= n_prefix[:, None])
    h = model.hidden(tokens, ages)[:, :-1][keep]
    return F.cross_entropy(model.lm_logits(h), target[keep]), int(keep.sum())


def schedule(step, total, warmup, lr):
    if step < warmup:
        return lr * (step + 1) / warmup
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup)))))


def make_optimizer(model, lr, weight_decay):
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95))


def init_wandb(args, job, config):
    return wandb.init(project=WANDB_PROJECT, job_type=job, name=config.get("run_name", job), mode=args.wandb,
                      config=config, dir=paths.REPO_ROOT / "outputs")


# --- pretrain -------------------------------------------------------------------------------

def pretrain(args):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    vocab, (train_tls, dev_tls), _ = load_prepared("pretrain", "dev_full")
    dev = device()
    cfg = GPTConfig(vocab_size=len(vocab), n_ages=timeline.N_AGES, n_labels=len(data.load_targets()),
                    max_len=args.max_len, n_layer=args.n_layer, n_head=args.n_head, d_model=args.d_model,
                    dropout=args.dropout)
    model = GPT(cfg).to(dev)
    dev_windows = lm_windows(dev_tls.values(), vocab, args.max_len, args.max_cond)
    steps_per_epoch = math.ceil(len(lm_windows(train_tls.values(), vocab, args.max_len, args.max_cond, rng))
                                / args.batch_size)
    total = steps_per_epoch * args.epochs
    opt = make_optimizer(model, args.lr, args.weight_decay)
    run = init_wandb(args, "pretrain", {**vars(args), **cfg.__dict__, "n_params": model.n_params(),
                                        "train_patients": len(train_tls), "dev_patients": len(dev_tls),
                                        "device": str(dev)})
    print(f"{model.n_params():,} parameters on {dev}; {steps_per_epoch} steps/epoch; "
          f"{len(dev_windows)} dev windows")

    best, bad, step = float("inf"), 0, 0
    CKPT_DIR.mkdir(exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        windows = lm_windows(train_tls.values(), vocab, args.max_len, args.max_cond, rng)
        order = rng.permutation(len(windows))
        t = time.time()
        for b in range(0, len(order), args.batch_size):
            for g in opt.param_groups:
                g["lr"] = schedule(step, total, args.warmup, args.lr)
            loss, _ = lm_loss(model, [windows[i] for i in order[b:b + args.batch_size]], dev)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 20 == 0:
                run.log({"pretrain/train_loss": loss.item(), "pretrain/lr": opt.param_groups[0]["lr"],
                         "epoch": epoch}, step=step)
        dev_loss = evaluate_lm(model, dev_windows, args.batch_size, dev)
        run.log({"pretrain/dev_loss": dev_loss, "pretrain/dev_ppl": math.exp(dev_loss), "epoch": epoch + 1}, step=step)
        print(f"epoch {epoch + 1:3d}  train {loss.item():.4f}  dev {dev_loss:.4f}  ({time.time() - t:.0f}s)")
        if dev_loss < best:
            best, bad = dev_loss, 0
            torch.save({**model.checkpoint(), "epoch": epoch + 1, "dev_loss": dev_loss}, CKPT_DIR / "pretrain.pt")
        else:
            bad += 1
            if bad >= args.patience:
                break
    run.summary["best_dev_loss"] = best
    run.finish()
    print(f"best dev loss {best:.4f}; checkpoint {CKPT_DIR / 'pretrain.pt'}")


@torch.no_grad()
def evaluate_lm(model, windows, batch_size, dev) -> float:
    model.eval()
    total, n = 0.0, 0
    for b in range(0, len(windows), batch_size):
        loss, k = lm_loss(model, windows[b:b + batch_size], dev)
        total, n = total + loss.item() * k, n + k
    return total / n


# --- finetune -------------------------------------------------------------------------------

@torch.no_grad()
def predict(model, items, batch_size, dev) -> np.ndarray:
    model.eval()
    out = []
    for b in range(0, len(items), batch_size):
        tokens, ages, lengths = pad(items[b:b + batch_size], dev)
        out.append(torch.sigmoid(model.classify(model.hidden(tokens, ages), lengths)).float().cpu().numpy())
    return np.concatenate(out)


def masked_bce(logits, y, at_risk) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (loss * at_risk).sum() / at_risk.sum().clamp(min=1)


def finetune(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    vocab, (train_tls, val_tls, test_tls), dev_ids = load_prepared("train", "val", "test")
    codes = data.load_targets()["CODE"].tolist()
    dev = device()
    name = f"{args.init}{'' if args.year else '_noyear'}_s{args.seed}"

    if args.init == "pretrained":
        ckpt = torch.load(CKPT_DIR / "pretrain.pt", map_location="cpu", weights_only=False)
        model = GPT.from_checkpoint(ckpt)
        print(f"initialised from pretraining epoch {ckpt['epoch']} (dev loss {ckpt['dev_loss']:.4f})")
    else:
        model = GPT(GPTConfig(vocab_size=len(vocab), n_ages=timeline.N_AGES, n_labels=len(codes),
                              max_len=args.max_len, n_layer=args.n_layer, n_head=args.n_head,
                              d_model=args.d_model, dropout=args.dropout))
    model.to(dev)
    max_len = model.cfg.max_len

    sets = {}
    for s, tls in (("train", train_tls), ("val", val_tls), ("test", test_tls)):
        tables, anchors = features.load_split(s)
        prior = features.prior_diagnoses(tables, anchors, codes)
        labels = features.load_labels(s).loc[anchors.index, codes] if s != "test" else None
        groups = {"fit": anchors.index.difference(dev_ids), "dev": anchors.index.intersection(dev_ids)} \
            if s == "train" else {s: anchors.index}
        for g, ids in groups.items():
            sets[g] = {"ids": ids, "prior": prior.loc[ids],
                       "labels": None if labels is None else labels.loc[ids],
                       "items": [anchor_inputs(tls[i], vocab, max_len, args.max_cond, args.year) for i in ids]}
    fit = sets["fit"]
    y_fit = torch.tensor(fit["labels"].to_numpy(), dtype=torch.float32)
    risk_fit = torch.tensor(~fit["prior"].to_numpy(), dtype=torch.float32)

    steps_per_epoch = math.ceil(len(fit["items"]) / args.batch_size)
    total = steps_per_epoch * args.epochs
    opt = make_optimizer(model, args.lr, args.weight_decay)
    run = init_wandb(args, "finetune", {**vars(args), **model.cfg.__dict__, "run_name": name,
                                        "n_params": model.n_params(), "fit_patients": len(fit["ids"]),
                                        "dev_patients": len(sets["dev"]["ids"]), "device": str(dev)})
    print(f"{name}: {model.n_params():,} parameters on {dev}; fit {len(fit['ids'])}, dev {len(sets['dev']['ids'])}")

    def scored(g):
        p = pd.DataFrame(predict(model, sets[g]["items"], args.batch_size, dev), index=sets[g]["ids"], columns=codes)
        return p.mask(sets[g]["prior"].to_numpy(), 0.0)

    best, bad, step = float("inf"), 0, 0
    CKPT_DIR.mkdir(exist_ok=True)
    ckpt_path = CKPT_DIR / f"finetune_{name}.pt"
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(fit["items"]))
        for b in range(0, len(order), args.batch_size):
            idx = order[b:b + args.batch_size]
            for g in opt.param_groups:
                g["lr"] = schedule(step, total, args.warmup, args.lr)
            tokens, ages, lengths = pad([fit["items"][i] for i in idx], dev)
            loss = masked_bce(model.classify(model.hidden(tokens, ages), lengths), y_fit[idx].to(dev),
                              risk_fit[idx].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
        p_dev = scored("dev")
        y_dev = sets["dev"]["labels"]
        risk = ~sets["dev"]["prior"].to_numpy()
        eps = 1e-7
        bce = -(y_dev * np.log(p_dev + eps) + (1 - y_dev) * np.log(1 - p_dev + eps)).to_numpy()
        dev_loss = float((bce * risk).sum() / risk.sum())
        m = metrics.macro(y_dev, p_dev)
        run.log({"finetune/train_loss": loss.item(), "finetune/dev_loss": dev_loss,
                 "finetune/dev_macro_auroc": m["macro_auroc"], "finetune/dev_map": m["map"],
                 "finetune/lr": opt.param_groups[0]["lr"], "epoch": epoch + 1}, step=step)
        print(f"epoch {epoch + 1:3d}  train {loss.item():.4f}  dev loss {dev_loss:.4f}  "
              f"AUROC {m['macro_auroc']:.3f}  mAP {m['map']:.3f}")
        if dev_loss < best:
            best, bad = dev_loss, 0
            torch.save({**model.checkpoint(), "epoch": epoch + 1, "dev_loss": dev_loss, "vocab": vocab.to_dict(),
                        "codes": codes, "args": vars(args)}, ckpt_path)
        else:
            bad += 1
            if bad >= args.patience:
                break

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    preds = {g: scored(g) for g in ("val", "test")}
    for g, p in preds.items():
        p.rename_axis("patient_id").to_csv(out / f"predictions_{g}.csv")
    y_val = sets["val"]["labels"]
    per_cond = metrics.per_condition(y_val, preds["val"]).rename_axis("CODE").reset_index()
    per_cond.merge(data.load_targets(), on="CODE").to_csv(out / "val_metrics.csv", index=False)
    boot = metrics.bootstrap_macro(y_val, preds["val"], seed=SEED)
    lo, hi = boot.quantile(0.025), boot.quantile(0.975)
    summary = {"model": name, "best_epoch": ckpt["epoch"], "macro_auroc": per_cond["auroc"].mean(),
               "auroc_lo": lo["macro_auroc"], "auroc_hi": hi["macro_auroc"], "map": per_cond["ap"].mean(),
               "map_lo": lo["map"], "map_hi": hi["map"]}
    pd.DataFrame([summary]).to_csv(out / "val_summary.csv", index=False)
    run.summary.update({f"val/{k}": v for k, v in summary.items() if k != "model"})
    run.log({"val/per_condition": wandb.Table(dataframe=per_cond)})
    run.finish()

    print(f"\nval (best epoch {ckpt['epoch']}): AUROC {summary['macro_auroc']:.3f} "
          f"[{summary['auroc_lo']:.3f}, {summary['auroc_hi']:.3f}]   mAP {summary['map']:.3f} "
          f"[{summary['map_lo']:.3f}, {summary['map_hi']:.3f}]")
    baseline = paths.REPO_ROOT / "outputs" / "baseline" / "val_summary.csv"
    if baseline.exists():
        for r in pd.read_csv(baseline).itertuples():
            print(f"  baseline {r.model:10s} AUROC {r.macro_auroc:.3f}   mAP {r.map:.3f}")
    print(f"written to {out}")


# --- CLI ------------------------------------------------------------------------------------

def main():
    sys.stdout.reconfigure(line_buffering=True)  # so redirected logs fill as training runs
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("prepare")
    for stage, lr, epochs, patience in (("pretrain", 1e-3, 60, 5), ("finetune", 3e-4, 40, 6)):
        p = sub.add_parser(stage)
        p.add_argument("--lr", type=float, default=lr)
        p.add_argument("--epochs", type=int, default=epochs)
        p.add_argument("--patience", type=int, default=patience)
        p.add_argument("--batch-size", type=int, default=32)
        p.add_argument("--warmup", type=int, default=200)
        p.add_argument("--weight-decay", type=float, default=0.1)
        p.add_argument("--max-cond", type=int, default=64, help="most distinct conditions in the history prefix")
        p.add_argument("--max-len", type=int, default=1024)
        p.add_argument("--n-layer", type=int, default=4)
        p.add_argument("--n-head", type=int, default=4)
        p.add_argument("--d-model", type=int, default=128)
        p.add_argument("--dropout", type=float, default=0.2)
        p.add_argument("--wandb", choices=["online", "offline", "disabled"], default="offline")
    ft = sub.choices["finetune"]
    ft.add_argument("--init", choices=["pretrained", "scratch"], required=True)
    ft.add_argument("--no-year", dest="year", action="store_false",
                    help="leave the anchor's calendar year out of the input (see features.py on anchor_year)")
    ft.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    {"prepare": prepare, "pretrain": pretrain, "finetune": finetune}[args.stage](args)


if __name__ == "__main__":
    main()
