"""Figures for the technical report, written to report/figures/.

    uv run python scripts/plot_report_figures.py

Training curves are read from the run logs in outputs/transformer/, which print the same per-epoch values the
runs log to wandb. The pretraining train curve is instead the epoch mean of the train losses logged to wandb
every 20 steps, read from the offline run file (the log prints only each epoch's last batch). The
per-condition figure scores val predictions written by train_transformer.py, compare_models.py --write and
baseline.py.
"""

import json
import math
import re
import struct
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ehrfc import data, features, metrics, paths

sys.path.insert(0, str(paths.REPO_ROOT / "scripts"))
from compare_models import load  # noqa: E402

LOGS = paths.REPO_ROOT / "outputs" / "transformer"
OUT = paths.REPO_ROOT / "report" / "figures"
PRETRAIN_RUN = "hpwgg4i8"  # wandb run 'pretrain', the checkpoint every fine-tuning run starts from
STEPS_PER_EPOCH = 134
# the report's final results leave out the anchor year (--no-year) in both models
SUBMITTED = "transformer/pretrained_noyear_multianchor_avg"
SEEDS = [f"pretrained_noyear_multianchor_s{s}" for s in range(3)]
GBM = "baseline:gbm_noyear"
# categorical slots 1-3 of the reference palette (dataviz skill), validated for all pairs on a light surface
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "lines.linewidth": 1.5, "legend.frameon": False, "savefig.dpi": 200,
})

PRETRAIN = re.compile(r"^epoch\s+(\d+)\s+train ([\d.]+)\s+dev ([\d.]+)")
FINETUNE = re.compile(r"^epoch\s+(\d+)\s+train ([\d.]+)\s+dev loss ([\d.]+)\s+AUROC ([\d.]+)\s+mAP ([\d.]+)")


def parse(path, pattern, cols) -> pd.DataFrame:
    rows = [m.groups() for line in path.read_text().splitlines() if (m := pattern.match(line))]
    return pd.DataFrame(rows, columns=cols).astype(float).set_index("epoch")


def wandb_history(run_id: str) -> pd.DataFrame:
    """History rows of an offline wandb run, read from its .wandb file: a LevelDB-style log of protobuf
    records in 32 KiB blocks, after a 7-byte header. The installed wandb has no Python reader for it."""
    from wandb.proto import wandb_internal_pb2 as pb

    (path,) = (paths.REPO_ROOT / "outputs" / "wandb").glob(f"offline-run-*-{run_id}/run-{run_id}.wandb")
    data, pos, parts, rows = path.read_bytes(), 7, b"", []
    while pos < len(data):
        block_end = (pos // 32768 + 1) * 32768
        if block_end - pos < 7:  # too little room left for a record header: the block is padded
            pos = block_end
            continue
        _, length, kind = struct.unpack("<IHB", data[pos:pos + 7])
        payload, pos = data[pos + 7:pos + 7 + length], pos + 7 + length
        if kind == 0:  # zero padding to the end of the block
            pos = block_end
            continue
        parts = payload if kind in (1, 2) else parts + payload  # 1 full, 2 first, 3 middle, 4 last
        if kind in (1, 4):
            record = pb.Record()
            record.ParseFromString(parts)
            if record.WhichOneof("record_type") == "history":
                rows.append({i.key or "/".join(i.nested_key): json.loads(i.value_json) for i in record.history.item})
    return pd.DataFrame(rows)


def pretraining_curves():
    h = parse(LOGS / "pretrain.log", PRETRAIN, ["epoch", "train", "dev"])
    # the log prints only each epoch's last batch, so the train curve is the epoch mean of the batches wandb
    # logged every 20 steps; _step counts updates, so epoch e holds steps 134(e-1)+1 .. 134e
    w = wandb_history(PRETRAIN_RUN).dropna(subset=["pretrain/train_loss"])
    train = w.groupby(w["_step"].map(lambda s: math.ceil(s / STEPS_PER_EPOCH)))["pretrain/train_loss"].mean()
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    ax.plot(train.index, train.to_numpy(), color=C1, label="train (epoch mean, dropout on)")
    ax.plot(h.index, h["dev"], color=C2, label="dev")
    best = h["dev"].idxmin()
    ax.axvline(best, color=MUTED, linewidth=0.8, linestyle=":")
    ax.annotate(f"lowest dev loss, epoch {best:.0f}", (best, 2.0), xytext=(-4, 0), textcoords="offset points",
                ha="right", color=MUTED)
    ax.set(xlabel="epoch", ylabel="cross-entropy (nats/token)")
    ax.legend(loc="upper center")
    fig.tight_layout()
    fig.savefig(OUT / "pretrain_curves.pdf")


def finetuning_curves():
    cols = ["epoch", "train", "dev_loss", "dev_auroc", "dev_map"]
    runs = {s: parse(LOGS / f"finetune_{s}.log", FINETUNE, cols) for s in SEEDS}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    panels = [("train", "train loss (masked BCE)"), ("dev_loss", "dev loss (masked BCE)"), ("dev_map", "dev mAP")]
    for ax, (col, title) in zip(axes, panels):
        for (name, h), color in zip(runs.items(), (C1, C2, C3)):
            ax.plot(h.index, h[col], color=color, marker="o", markersize=3, label=f"seed {name[-1]}")
            best = h["dev_loss"].idxmin()
            ax.plot(best, h.loc[best, col], marker="o", markersize=7, markerfacecolor="none", color=color)
        ax.set(title=title, xlabel="epoch")
        ax.title.set_color(INK)
    axes[0].legend(loc="upper right")
    fig.text(0.99, 0.01, "open circle: epoch kept (lowest dev loss)", ha="right", va="bottom", color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "finetune_curves.pdf")


def per_condition():
    targets = data.load_targets()
    names = dict(zip(targets["CODE"].astype(str), targets["DESCRIPTION"].str.replace(r" \((disorder|finding)\)", "",
                                                                                    regex=True)))
    y = features.load_labels("val")
    y.columns = y.columns.astype(str)
    tr = metrics.per_condition(y, load(SUBMITTED, "val"))
    gbm = metrics.per_condition(y, load(GBM, "val"))
    df = pd.DataFrame({"n_pos": tr["n_pos"], "tr": tr["ap"], "gbm": gbm["ap"]}).sort_values("tr")
    prevalence = df["n_pos"] / len(y)

    fig, ax = plt.subplots(figsize=(7.0, 7.6))
    rows = range(len(df))
    ax.hlines(rows, df[["tr", "gbm"]].min(axis=1), df[["tr", "gbm"]].max(axis=1), color=GRID, linewidth=2)
    ax.scatter(prevalence, rows, marker="|", s=60, color=MUTED, label="chance (val prevalence)", zorder=2)
    ax.scatter(df["tr"], rows, s=22, color=C1, label="transformer, extra anchors (3 seeds)", zorder=3,
               edgecolors="white", linewidths=0.6)
    ax.scatter(df["gbm"], rows, s=22, color=C2, label="gradient boosting", zorder=3, edgecolors="white",
               linewidths=0.6)
    ax.set_yticks(list(rows), [f"{names[c][:46]}  (n={n})" for c, n in df["n_pos"].items()], fontsize=7)
    ax.set(xlabel="average precision on val", xlim=(0, 1), ylim=(-0.7, len(df) - 0.3))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "per_condition_ap.pdf")
    df.assign(prevalence=prevalence, name=df.index.map(names)).to_csv(OUT / "per_condition_ap.csv")


def model_comparison():
    """Macro AUROC and mAP of every model in the report's results table, each with its own 95% bootstrap
    interval (1,000 patient resamples, as compare_models.py). Point ranges show that the models overlap in
    AUROC but separate in mAP."""
    ens = lambda base: "+".join(f"transformer/{base}_s{s}" for s in range(3))  # noqa: E731
    models = {
        "Prevalence": "baseline:prevalence",
        "Age + sex": "baseline:age_sex",
        "Logistic regression": "baseline:logreg_noyear",
        "Gradient boosting": GBM,
        "Transformer, scratch (1 seed)": "transformer/scratch_noyear_s0",
        "Transformer, pretrained (1 seed)": "transformer/pretrained_noyear_s0",
        "Transformer, pretrained (3 seeds)": ens("pretrained_noyear"),
        "Main model: + extra anchors (3 seeds)": SUBMITTED,
    }
    y = features.load_labels("val")
    y.columns = y.columns.astype(str)
    rows = []
    for name, spec in models.items():
        s = load(spec, "val")
        point, boot = metrics.macro(y, s), metrics.bootstrap_macro(y, s, n=1000)
        lo, hi = boot.quantile(0.025), boot.quantile(0.975)
        rows.append({"model": name, **{f"{k}{suffix}": v[k] for suffix, v in (("", point), ("_lo", lo), ("_hi", hi))
                                       for k in ("macro_auroc", "map")}})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "model_comparison.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    pos = list(range(len(df)))[::-1]  # first model at the top
    for ax, (col, title) in zip(axes, (("macro_auroc", "macro AUROC"), ("map", "mAP"))):
        ax.hlines(pos, df[f"{col}_lo"], df[f"{col}_hi"], color=C1, linewidth=2)
        ax.scatter(df[col], pos, s=28, color=C1, zorder=3, edgecolors="white", linewidths=0.8)
        ax.set(title=title, xlabel="val, 95% bootstrap interval")
        ax.title.set_color(INK)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(pos, df["model"], fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.pdf")


def precondition_steps():
    """Two steps behind boosting's lead on obesity and recurrent rectal polyp, as val AUROC over at-risk
    patients: (1) scores separate the precondition group (obesity: under 50 at the anchor; polyp: a prior
    colonoscopy, polypectomy or polyp) from the other at-risk patients; (2) within that group, scores separate
    the patients newly diagnosed in the window from the rest."""
    y = features.load_labels("val")
    y.columns = y.columns.astype(str)
    tables, anchors = features.load_split("val")
    prior = features.prior_diagnoses(tables, anchors, list(y.columns)).reindex(y.index)
    birth = tables["patients"].set_index("Id")["BIRTHDATE"].reindex(y.index)
    age = (anchors.reindex(y.index) - birth).dt.days / 365.25
    pr, cond = tables["procedures"], tables["conditions"]
    polyp = set(pr.loc[pr["DESCRIPTION"].str.contains("polypectomy|colonoscopy", case=False), "PATIENT"]) \
        | set(cond.loc[cond["DESCRIPTION"].str.contains("polyp", case=False), "PATIENT"])
    cases = {"Obesity (group: under 50)": ("162864005", age < 50),
             "Recurrent rectal polyp (group: prior polyp care)":
                 ("713197008", pd.Series(y.index.isin(list(polyp)), index=y.index))}
    scores = {"transformer, extra anchors (3 seeds)": load(SUBMITTED, "val"), "gradient boosting": load(GBM, "val")}
    steps = ["1. finds the at-risk group", "2. ranks within the group"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=True)
    for ax, (title, (code, group)) in zip(axes, cases.items()):
        risk = ~prior[code]
        g = risk & group
        vals = {}
        for (name, s), color in zip(scores.items(), (C1, C2)):
            s = s.loc[y.index, code]
            vals[name] = [metrics.roc_auc_score(group[risk], s[risk]), metrics.roc_auc_score(y[code][g], s[g])]
            ax.scatter(vals[name], [1, 0], s=36, color=color, zorder=3, edgecolors="white", linewidths=0.8, label=name)
        a, b = vals.values()
        ax.hlines([1, 0], [min(p) for p in zip(a, b)], [max(p) for p in zip(a, b)], color=GRID, linewidth=2)
        ax.set_title(title, fontsize=8)
        ax.set(xlim=(0.5, 1.0), xlabel="val AUROC (at-risk patients)", ylim=(-0.6, 1.6))
        ax.title.set_color(INK)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks([1, 0], steps)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / "precondition_steps.pdf")


def fatal_events():
    """Days from a new diagnosis (first-ever, inside the five-year window) to the patient's death, one dot per
    case, for train and val patients at their official anchor. Heart failure is shown for contrast."""
    codes = {"Myocardial infarction": "22298006", "Pneumonia": "233604007", "Heart failure (contrast)": "88805009"}
    patients = data.load_table("patients", "train_val").set_index("Id")
    conditions = data.load_table("conditions", "train_val")
    rows = []
    for split in ("train", "val"):
        tables, anchors = features.load_split(split)
        y = features.load_labels(split)
        y.columns = y.columns.astype(str)
        prior = features.prior_diagnoses(tables, anchors, list(y.columns)).reindex(y.index)
        for name, code in codes.items():
            ids = y.index[y[code].astype(bool) & ~prior[code]]
            first = conditions[conditions["CODE"].astype(str) == code].groupby("PATIENT")["START"].min()
            days = (patients.loc[ids, "DEATHDATE"] - first.reindex(ids)).dt.days
            rows += [{"condition": name, "days": d} for d in days]  # NaN = alive at the end of the record
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    jitter = np.random.default_rng(0)
    labels = []
    for i, name in enumerate(codes):
        d = df.loc[df["condition"] == name, "days"]
        died = d.dropna()
        pos = len(codes) - 1 - i
        ax.scatter(died + 1, pos + jitter.uniform(-0.18, 0.18, len(died)), s=9, color=C1, alpha=0.6, linewidths=0)
        labels.append(f"{name}\n{len(d)} cases, {d.notna().mean():.0%} died, median {died.median():.0f} days")
    ax.set_xscale("log")
    ax.set_xticks([1, 31, 366, 1827], ["same day", "1 month", "1 year", "5 years"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks(range(len(codes)), labels[::-1], fontsize=7)
    ax.set(xlabel="time from first diagnosis to death (train + val cases in the window)", ylim=(-0.6, len(codes) - 0.4))
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "fatal_events.pdf")


def precursor_shares():
    """Share of train patients with a precursor diagnosed before the anchor, among the at-risk patients who die
    in the window: new cases of the condition vs everyone else who died. Death dates come from the train/val
    patient records, which no model uses."""
    pairs = {"Myocardial infarction": ("22298006", "53741008", "coronary heart disease"),
             "Pneumonia": ("233604007", "26929004", "Alzheimer's disease")}
    tables, anchors = features.load_split("train")
    y = features.load_labels("train")
    y.columns = y.columns.astype(str)
    prior = features.prior_diagnoses(tables, anchors, list(y.columns)).reindex(y.index)
    died = data.load_table("patients", "train_val").set_index("Id")["DEATHDATE"].notna().reindex(y.index)
    cond = tables["conditions"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), sharex=True)
    for ax, (name, (code, precursor, label)) in zip(axes, pairs.items()):
        has = pd.Series(y.index.isin(cond.loc[cond["CODE"].astype(str) == precursor, "PATIENT"]), index=y.index)
        group = ~prior[code] & died
        case = group & y[code].astype(bool)
        rows = [("new cases", case, C1), ("other patients who died", group & ~case, C2)]
        for pos, (row, mask, color) in zip((1, 0), rows):
            k, n = int((has & mask).sum()), int(mask.sum())
            ax.barh(pos, k / n, height=0.5, color=color)
            inside = k / n > 0.5  # long bars carry their label inside, so it stays within the figure
            ax.text(k / n - 0.02 if inside else k / n + 0.02, pos, f"{k / n:.0%} ({k} of {n})", va="center",
                    ha="right" if inside else "left", fontsize=7, color="white" if inside else INK)
        ax.set_yticks([1, 0], [r for r, _, _ in rows], fontsize=7)
        ax.set_title(f"{name}\nprecursor: {label}", fontsize=8)
        ax.title.set_color(INK)
        ax.set(xlim=(0, 1.0))
        ax.set_axisbelow(True)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
        ax.grid(axis="y", visible=False)
    fig.supxlabel("share with the precursor before the anchor (train patients at risk who died in the window)", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "precursor_shares.pdf")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pretraining_curves()
    finetuning_curves()
    per_condition()
    model_comparison()
    precondition_steps()
    fatal_events()
    precursor_shares()
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
