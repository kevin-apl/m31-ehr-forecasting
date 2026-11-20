"""Plot whether HEALTHCARE_EXPENSES / HEALTHCARE_COVERAGE include the post-anchor years.

Top row: on train/val, each total against years lived to the end of the record, with the binned
median curve. Bottom row: test values compared with that curve read at the age at the anchor
(what a recomputed total would match) and at the anchor + 5 years (what an untouched lifetime
total would match), as the median log-residual by age band.

Run with `uv run python scripts/plot_costs.py`; writes outputs/eda/healthcare_costs.png.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ehrfc import data, paths

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
COLUMNS = {"HEALTHCARE_EXPENSES": "Healthcare expenses (patient paid)",
           "HEALTHCARE_COVERAGE": "Healthcare coverage (payer paid)"}
CURVE_BINS = np.arange(0, 115, 5)
AGE_BANDS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 110]


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def median_curve(years, values):
    med = values.groupby(pd.cut(years, CURVE_BINS), observed=False).median()
    centers, ok = CURVE_BINS[:-1] + 2.5, med.notna().to_numpy()
    return centers[ok], med.to_numpy()[ok]


def main():
    enc = data.load_table("encounters", "train_val")
    p = data.load_table("patients", "train_val").set_index("Id")
    pt = data.load_table("patients", "test").set_index("Id")
    anc_te = data.load_test_anchors().set_index("Id")["anchor_date"]
    years_tv = (data.last_encounter(enc).reindex(p.index) - p["BIRTHDATE"]).dt.days / 365.25
    age_te = (anc_te.reindex(pt.index) - pt["BIRTHDATE"]).dt.days / 365.25

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), facecolor=SURFACE)
    for col_idx, (col, title) in enumerate(COLUMNS.items()):
        values = p[col]
        x, y = median_curve(years_tv, values)
        r = np.corrcoef(years_tv, values)[0, 1]

        ax = axes[0, col_idx]
        style(ax)
        pos = values > 0
        ax.scatter(years_tv[pos], values[pos], s=8, color=BLUE, alpha=0.25, linewidths=0)
        ax.plot(x, y, color=INK, linewidth=2)
        ax.set_yscale("log")
        ax.set_xlabel("Years lived to end of record", color=INK_2)
        ax.set_ylabel(f"{col} (USD, log scale)", color=INK_2)
        zeros = f"; {int((~pos).sum())} zero values not shown" if (~pos).any() else ""
        ax.set_title(f"{title}, train/val (n={len(p)})\nPearson r = {r:.2f}; line = median per 5-year bin{zeros}",
                     color=INK, fontsize=10, loc="left")

        ax = axes[1, col_idx]
        style(ax)
        band = pd.cut(age_te, AGE_BANDS, right=False)
        for label, years, color in (("Read at age at anchor (recomputed at truncation)", age_te, ORANGE),
                                    ("Read at age at anchor + 5 years (full lifetime)", age_te + 5, BLUE)):
            resid = np.log1p(pt[col]) - np.log1p(np.interp(years, x, y))
            g = resid.groupby(band, observed=True)
            centers = [iv.left + (iv.right - iv.left) / 2 for iv in g.median().index]
            ax.plot(centers, g.median(), color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=2, label=label)
        counts = band.value_counts(sort=False)
        ax.axhline(0, color=INK_2, linewidth=1, linestyle="--")
        ax.set_xticks([iv.left + (iv.right - iv.left) / 2 for iv in counts.index])
        ax.set_xticklabels([f"{iv.left}-{iv.right}\nn={n}" for iv, n in counts.items()], fontsize=8)
        ax.set_xlabel("Test patient age at anchor (years)", color=INK_2)
        ax.set_ylabel("log(test value) - log(train/val curve)", color=INK_2)
        ax.set_title(f"Test {col}: which age explains the values?\nMedian log-residual per age band; on the dashed line = match",
                     color=INK, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper right")

    fig.tight_layout()
    out = paths.REPO_ROOT / "outputs" / "eda" / "healthcare_costs.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
