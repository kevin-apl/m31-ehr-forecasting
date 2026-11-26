"""Compare models on val: macro AUROC / mAP with bootstrap CIs, and paired differences against the first model.

    uv run python scripts/compare_models.py transformer/pretrained_s0 transformer/scratch_s0 baseline:gbm
    uv run python scripts/compare_models.py transformer/pretrained_map_s0+transformer/pretrained_map_s1 \
        baseline:gbm --write transformer/pretrained_map_avg

A model is a run folder under outputs/ holding predictions_{val,test}.csv, or `baseline:<family>` for
outputs/baseline/predictions_{val,test}_<family>.csv. Joining models with `+` averages their predicted
probabilities (an ensemble of seeds). `--write` saves the first model's val and test predictions to a new
run folder, which is how an ensemble gets a predictions_test.csv in the submission format. `--exclude`
leaves conditions out of the macro metrics, e.g. `--exclude 230690007` (stroke) for models using genomics,
which encodes it; written predictions always keep every condition.
"""

import argparse

import pandas as pd

from ehrfc import data, features, metrics, paths

OUTPUTS = paths.REPO_ROOT / "outputs"


def load(spec: str, split: str) -> pd.DataFrame:
    parts = []
    for one in spec.split("+"):
        if one.startswith("baseline:"):
            path = OUTPUTS / "baseline" / f"predictions_{split}_{one.removeprefix('baseline:')}.csv"
        else:
            path = OUTPUTS / one / f"predictions_{split}.csv"
        p = pd.read_csv(path, index_col="patient_id")
        p.columns = p.columns.astype(str)
        parts.append(p)
    return sum(parts) / len(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", help="the first one is the reference for paired differences")
    parser.add_argument("--n", type=int, default=1000, help="bootstrap resamples")
    parser.add_argument("--write", help="run folder under outputs/ to save the first model's predictions to")
    parser.add_argument("--exclude", nargs="+", default=[], metavar="CODE", help="conditions left out of the metrics")
    args = parser.parse_args()

    codes = data.load_targets()["CODE"].tolist()
    unknown = set(args.exclude) - {str(c) for c in codes}
    if unknown:
        parser.error(f"not target condition codes: {', '.join(sorted(unknown))}")
    y = features.load_labels("val")[[c for c in codes if str(c) not in args.exclude]]
    scores = {m: load(m, "val") for m in args.models}
    ref = args.models[0]

    print(f"val, {len(y)} patients, {y.shape[1]} conditions"
          f"{f' (excluding {', '.join(args.exclude)})' if args.exclude else ''}; "
          f"95% patient-bootstrap CIs over {args.n} resamples")
    for m, s in scores.items():
        point = metrics.macro(y, s)
        boot = metrics.bootstrap_macro(y, s, n=args.n)
        lo, hi = boot.quantile(0.025), boot.quantile(0.975)
        print(f"  {m:45s} AUROC {point['macro_auroc']:.3f} [{lo['macro_auroc']:.3f}, {hi['macro_auroc']:.3f}]  "
              f"mAP {point['map']:.3f} [{lo['map']:.3f}, {hi['map']:.3f}]")
    if len(scores) > 1:
        print(f"\npaired: {ref} minus each model")
        for m, r in metrics.paired_bootstrap(y, scores, ref, n=args.n).iterrows():
            print(f"  {m:45s} AUROC {r.d_auroc:+.3f} [{r.d_auroc_lo:+.3f}, {r.d_auroc_hi:+.3f}]  "
                  f"mAP {r.d_map:+.3f} [{r.d_map_lo:+.3f}, {r.d_map_hi:+.3f}]")

    if args.write:
        out = OUTPUTS / args.write
        out.mkdir(parents=True, exist_ok=True)
        for split in ("val", "test"):
            load(ref, split)[codes].rename_axis("patient_id").to_csv(out / f"predictions_{split}.csv")
        print(f"\nwrote {ref} to {out}")


if __name__ == "__main__":
    main()
