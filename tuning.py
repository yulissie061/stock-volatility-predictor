"""Walk forward LightGBM hyperparameter tuning, training window only.

The grid and the selection rule were written into OPTIMIZATION_LOG.md
before the first tuning run (2026-12-22, backlog 4 pre-declaration):

- Grid (24 combinations; n_estimators 400, subsample 0.9 and
  random_state 42 stay at the defaults): num_leaves in {15, 31, 63},
  learning_rate in {0.03, 0.05}, min_child_samples in {20, 40},
  colsample_bytree in {0.8, 1.0}.
- Per test year fold, the grid is scored only on SPY rows in the last
  365 calendar days of that fold's training window, with the usual 21
  trading day purge between the sub training rows and the validation
  block, by validation RMSE. The winner is retrained on the fold's
  full training window and predicts that fold's test year. Test data
  is never used for selection.
"""
import itertools

import pandas as pd

from features import DEFAULT_FEATURE_COLUMNS, HORIZON
from models import train_lightgbm
from backtest import rmse

GRID = [dict(num_leaves=nl, learning_rate=lr, min_child_samples=mcs,
             colsample_bytree=cs)
        for nl, lr, mcs, cs in itertools.product(
            (15, 31, 63), (0.03, 0.05), (20, 40), (0.8, 1.0))]


def walk_forward_tuned(dataset, primary="SPY", test_start="2020-01-01",
                       grid=GRID):
    """Return (predictions Series, chosen params by year, val RMSE by year)."""
    data = dataset.dropna(subset=DEFAULT_FEATURE_COLUMNS + ["target_rv_21"]).copy()
    calendar = data.index.unique().sort_values()
    test_years = sorted(data.loc[data.index >= test_start].index.year.unique())
    preds = {}
    chosen = {}
    val_scores = {}
    for year in test_years:
        block_start = pd.Timestamp(year=year, month=1, day=1)
        block_end = pd.Timestamp(year=year, month=12, day=31)
        pos = calendar.searchsorted(block_start)
        cutoff = calendar[max(0, pos - HORIZON - 1)]
        train_full = data.loc[data.index <= cutoff]
        # Validation block: SPY rows in the last 365 days of the
        # training window. Sub training rows are purged so none of
        # their target windows overlaps the validation block.
        val_start = cutoff - pd.Timedelta(days=365)
        val = train_full.loc[(train_full.index > val_start)
                             & (train_full["ticker"] == primary)]
        if val.empty or len(train_full) < 500:
            continue
        vpos = calendar.searchsorted(val.index.min())
        sub_cutoff = calendar[max(0, vpos - HORIZON - 1)]
        subtrain = data.loc[data.index <= sub_cutoff]
        best_params, best_rmse = None, float("inf")
        for combo in grid:
            model = train_lightgbm(subtrain, params=combo)
            p = model.predict(val[DEFAULT_FEATURE_COLUMNS])
            r = rmse(val["target_rv_21"], p)
            if r < best_rmse:
                best_rmse, best_params = r, combo
        chosen[str(year)] = best_params
        val_scores[str(year)] = best_rmse
        print(f"tuning fold {year}: best val RMSE {best_rmse:.4f} "
              f"with {best_params}", flush=True)
        model = train_lightgbm(train_full, params=best_params)
        test = data.loc[(data.index >= block_start) & (data.index <= block_end)
                        & (data["ticker"] == primary)]
        p = model.predict(test[DEFAULT_FEATURE_COLUMNS])
        for d, v in zip(test.index, p):
            preds[d] = float(v)
    return pd.Series(preds).sort_index(), chosen, val_scores
