"""Per-medication dispense rate by split, to show the DISPENSES leak on rows spanning the anchor.

For each medication row, rate = DISPENSES / months covered by the row as released:
  - START -> STOP when STOP is present,
  - START -> anchor for test rows whose STOP was blanked at truncation,
  - START -> last encounter for train/val rows that never stopped.
Rows covering less than one month are left out (a single dispense over a few days is not a rate).

One panel per drug, boxplots for train, val, test rows with a STOP, and test rows whose STOP was
blanked. If DISPENSES had been cut at the anchor, the last group would sit at the drug's usual rate.

Run with `uv run python scripts/plot_medication_dispenses.py`; writes
outputs/eda/medication_dispenses.png and prints a per-drug table.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ehrfc import data, paths

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
GROUP_COLORS = {"train": "#2a78d6", "val": "#eb6834", "test, STOP": "#1baf7a", "test, STOP blank": "#eda100"}
N_DRUGS = 20
MIN_MONTHS = 1.0

pd.set_option("display.width", 200)


def months_between(start, end):
    return (end - start).dt.days / 30.44


def dispense_rates():
    splits = data.load_splits().set_index("Id")["split"]
    m = data.load_table("medications", "train_val")
    mt = data.load_table("medications", "test")
    last = data.last_encounter(data.load_table("encounters", "train_val"))
    anc_te = data.load_test_anchors().set_index("Id")["anchor_date"]

    m_end = m["STOP"].fillna(m["PATIENT"].map(last))
    t_end = mt["STOP"].fillna(mt["PATIENT"].map(anc_te))
    rows = pd.concat([
        m.assign(end=m_end, stop_blanked=False),
        mt.assign(end=t_end, stop_blanked=mt["STOP"].isna()),
    ], ignore_index=True)
    rows["group"] = rows["PATIENT"].map(splits)
    rows.loc[rows["group"] == "test", "group"] = np.where(
        rows.loc[rows["group"] == "test", "stop_blanked"], "test, STOP blank", "test, STOP")
    rows["months"] = months_between(rows["START"], rows["end"])
    rows = rows[rows["months"] >= MIN_MONTHS]
    rows["rate"] = rows["DISPENSES"] / rows["months"]
    return rows


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot(rows, drugs):
    ncols = 5
    nrows = int(np.ceil(len(drugs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.0 * nrows), facecolor=SURFACE)
    for ax, code in zip(axes.flat, drugs):
        style(ax)
        d = rows[rows["CODE"] == code]
        groups = [d.loc[d["group"] == g, "rate"].to_numpy() for g in GROUP_COLORS]
        bp = ax.boxplot(groups, widths=0.55, patch_artist=True, showfliers=True,
                        medianprops={"color": INK, "linewidth": 1.5},
                        whiskerprops={"color": INK_2}, capprops={"color": INK_2},
                        flierprops={"marker": "o", "markersize": 3, "markerfacecolor": INK_2,
                                    "markeredgewidth": 0, "alpha": 0.5})
        for patch, color in zip(bp["boxes"], GROUP_COLORS.values()):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
            patch.set_edgecolor(color)
        ax.set_xticks(range(1, len(GROUP_COLORS) + 1))
        ax.set_xticklabels([f"{g.replace(', ', chr(10))}\nn={len(v)}" for g, v in zip(GROUP_COLORS, groups)],
                           fontsize=7.5)
        ax.set_yscale("log")
        name = d["DESCRIPTION"].iloc[0]
        ax.set_title(f"{name[:34]}{'...' if len(name) > 34 else ''}", fontsize=8.5, color=INK, loc="left")
    for ax in list(axes.flat)[len(drugs):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Dispenses per month (log)", color=INK_2, fontsize=9)
    fig.suptitle("Dispense rate per medication row (dispenses / months covered). Test rows whose STOP was blanked "
                 "at truncation are measured from START to the anchor", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = paths.REPO_ROOT / "outputs" / "eda" / "medication_dispenses.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, facecolor=SURFACE)
    return out


def main():
    rows = dispense_rates()
    blank_counts = rows[rows["stop_blanked"]].groupby("CODE").size()
    drugs = blank_counts.sort_values(ascending=False).head(N_DRUGS).index.tolist()

    shown = rows[rows["CODE"].isin(drugs)]
    table = shown.groupby(["CODE", "group"])["rate"].median().unstack()[list(GROUP_COLORS)]
    table["test_blank_rows"] = blank_counts.reindex(drugs)
    table = table.reindex(drugs)
    table.insert(0, "DESCRIPTION", rows.drop_duplicates("CODE").set_index("CODE")["DESCRIPTION"].str.slice(0, 40))
    print("median dispenses per month by group")
    print(table.round(2).to_string())
    covered = rows["stop_blanked"].sum()
    print(f"\nshown: {len(drugs)} drugs covering {int(blank_counts.reindex(drugs).sum())} of {int(covered)} "
          f"test STOP-blank rows (>= {MIN_MONTHS:g} month)")
    print(plot(rows, drugs))


if __name__ == "__main__":
    main()
