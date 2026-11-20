"""Scatter of per-patient encounter TOTAL_CLAIM_COST against patients.HEALTHCARE_COVERAGE, by split.

Left: claim costs summed over the rows each split releases (train/val full record, test pre-anchor).
Right: train/val claim costs summed only before each patient's anchor, as if truncated like test,
with coverage left as released. If test coverage includes the withheld five years, test points sit
above train/val on the left and on top of them on the right.

Run with `uv run python scripts/plot_claims_vs_coverage.py`; writes
outputs/eda/claims_vs_coverage.png.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ehrfc import data, paths

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SPLIT_COLORS = {"train": "#2a78d6", "val": "#eb6834", "test": "#1baf7a"}
BINS = np.logspace(2, 7, 21)


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xscale("log")
    ax.set_yscale("log")


def claim_totals(enc, anc=None):
    if anc is not None:
        enc = enc[enc["START"] < enc["PATIENT"].map(anc)]
    return enc.groupby("PATIENT")["TOTAL_CLAIM_COST"].sum()


def binned_median(x, y, min_n=10):
    b = pd.cut(x, BINS)
    g = y.groupby(b, observed=True)
    med = g.median()[g.size() >= min_n]
    centers = [np.sqrt(iv.left * iv.right) for iv in med.index]
    return centers, med.to_numpy()


def panel(ax, frames, title):
    style(ax)
    for split, df in frames.items():
        keep = (df["claims"] > 0) & (df["coverage"] > 0)
        df = df[keep]
        color = SPLIT_COLORS[split]
        ax.scatter(df["claims"], df["coverage"], s=9 if split != "test" else 14, color=color,
                   alpha=0.25 if split == "train" else 0.55, linewidths=0, zorder=2 if split != "test" else 3)
        x, y = binned_median(df["claims"], df["coverage"])
        ax.plot(x, y, color=color, linewidth=2.5, zorder=4)
        ax.plot([], [], color=color, linewidth=2.5, marker="o", markersize=6,
                label=f"{split} (n={len(df):,})")
    ax.set_xlabel("Sum of encounter TOTAL_CLAIM_COST in released rows (USD)", color=INK_2)
    ax.set_ylabel("patients.HEALTHCARE_COVERAGE (USD)", color=INK_2)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left", title="split; line = binned median",
              title_fontsize=8)


def main():
    splits = data.load_splits().set_index("Id")["split"]
    enc_tv = data.load_table("encounters", "train_val")
    enc_te = data.load_table("encounters", "test")
    cov_tv = data.load_table("patients", "train_val").set_index("Id")["HEALTHCARE_COVERAGE"]
    cov_te = data.load_table("patients", "test").set_index("Id")["HEALTHCARE_COVERAGE"]
    anc = data.compute_anchors(enc_tv).dt.normalize()

    def frame(claims, coverage, ids):
        return pd.DataFrame({"claims": claims.reindex(ids, fill_value=0), "coverage": coverage.reindex(ids)})

    test = frame(claim_totals(enc_te), cov_te, cov_te.index)
    full, cut = claim_totals(enc_tv), claim_totals(enc_tv, anc)
    as_released, truncated = {}, {}
    for split in ("train", "val"):
        ids = splits.index[splits == split]
        as_released[split] = frame(full, cov_tv, ids)
        truncated[split] = frame(cut, cov_tv, ids)
    as_released["test"] = truncated["test"] = test

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), facecolor=SURFACE, sharex=True, sharey=True)
    panel(axes[0], as_released, "As released: train/val claims cover the full record,\ntest claims stop at the anchor")
    panel(axes[1], truncated, "Train/val claims cut at the anchor (coverage untouched),\nthe way test would look if coverage was not recomputed")
    fig.tight_layout()
    out = paths.REPO_ROOT / "outputs" / "eda" / "claims_vs_coverage.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
