"""Write the leak-free train/val/test splits to data/splits/<split>/.

Run with `uv run python scripts/build_splits.py`. Each split folder holds one parquet file per table
(cut at the anchor, leaky columns dropped), anchors.csv, imaging_files.csv and genomics_files.csv;
train and val also get labels.csv. The truncation rules are in src/ehrfc/splits.py and docs/leakage.md.
"""

from ehrfc import paths, splits


def main():
    summary = splits.build()
    for split, s in summary.items():
        print(f"\n== {split}: {s['patients']} patients, {s['imaging']} imaging files, {s['genomics']} genomics files ==")
        for name, (before, after) in s["tables"].items():
            print(f"{name:16s} rows {before:9d} -> {after:9d}  (removed {before - after})")
    print(f"\nwritten to {paths.SPLITS_DIR}")


if __name__ == "__main__":
    main()
