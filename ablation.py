"""Feature ablation for backlog 5 (2026-12-23).

Backlog 2 expanded the feature set and LightGBM got worse on the same
walk forward test (SPY RMSE 0.1079 in v1 to 0.1123 expanded). This
module tests each added group on its own, with the same walk forward
basis, the same purge, the same default LightGBM parameters, and the
same SPY test dates as backtest.walk_forward_lightgbm. Groups:

- cross_sectional: cs_median_rv_21, rv21_rel_cs_median, rv21_minus_cs_median
- skew_kurt: ret_skew_21, ret_kurt_21
- garman_klass: garman_klass_21 (parkinson_21 was already in v1)

Configurations: the v1 set, the full expanded set, each leave one
group out version of the full set, and each add one group version of
the v1 set. Results are written to results/ablation.json. No group is
removed from features.py by this module; the keep or drop decision is
recorded in OPTIMIZATION_LOG.md and applied in features / dataset
defaults only as documented there.
"""
import json
import os

from features import (ALL_FEATURE_COLUMNS, FEATURE_COLUMNS,
                      CROSS_SECTIONAL_COLUMNS, EXPANSION_GROUPS,
                      EXPANSION_COLUMNS, V1_FEATURE_COLUMNS)
from backtest import walk_forward_lightgbm, score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

GROUP_CROSS_SECTIONAL = list(EXPANSION_GROUPS["cross_sectional"])
GROUP_SKEW_KURT = list(EXPANSION_GROUPS["skew_kurt"])
GROUP_GARMAN_KLASS = list(EXPANSION_GROUPS["garman_klass"])

GROUPS = EXPANSION_GROUPS
ADDED_COLUMNS = list(EXPANSION_COLUMNS)
V1_COLUMNS = list(V1_FEATURE_COLUMNS)


def _without(cols, drop):
    return [c for c in cols if c not in drop]


def _with(base, add):
    return base + [c for c in add if c not in base]


CONFIGS = {
    "v1": V1_COLUMNS,
    "full": list(ALL_FEATURE_COLUMNS),
    "full_no_cross_sectional": _without(ALL_FEATURE_COLUMNS, GROUP_CROSS_SECTIONAL),
    "full_no_skew_kurt": _without(ALL_FEATURE_COLUMNS, GROUP_SKEW_KURT),
    "full_no_garman_klass": _without(ALL_FEATURE_COLUMNS, GROUP_GARMAN_KLASS),
    "v1_plus_cross_sectional": _with(V1_COLUMNS, GROUP_CROSS_SECTIONAL),
    "v1_plus_skew_kurt": _with(V1_COLUMNS, GROUP_SKEW_KURT),
    "v1_plus_garman_klass": _with(V1_COLUMNS, GROUP_GARMAN_KLASS),
}


def run_ablation(dataset, primary="SPY", test_start="2020-01-01"):
    """Run every config on the same basis. Returns a results dict."""
    spy = dataset.loc[dataset["ticker"] == primary]
    target = spy["target_rv_21"]
    results = {}
    for name, cols in CONFIGS.items():
        preds, _imp = walk_forward_lightgbm(
            dataset, primary, test_start, feature_columns=cols)
        aligned_target = target.reindex(preds.index)
        ok = aligned_target.notna()
        results[name] = {
            "features": cols,
            "n_features": len(cols),
            **score(aligned_target[ok], preds[ok]),
        }
        print(f"{name}: rmse={results[name]['rmse']:.4f} "
              f"mae={results[name]['mae']:.4f} qlike={results[name]['qlike']:.3f} "
              f"n={results[name]['n']}", flush=True)
    return results


def main():
    from data import download_all
    from features import build_dataset
    frames = download_all()
    dataset = build_dataset(frames)
    results = run_ablation(dataset)
    out = {
        "test_note": "Walk forward, default LightGBM params, SPY, same purge and test dates for every config. See ablation.py.",
        "groups": GROUPS,
        "configs": results,
    }
    path = os.path.join(BASE_DIR, "results", "ablation.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}")
    return out


if __name__ == "__main__":
    main()
