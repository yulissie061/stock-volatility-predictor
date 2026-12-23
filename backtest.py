"""Walk forward, expanding window evaluation with no lookahead.

The pooled LightGBM is retrained once per test year on every row whose
target window ends before that test year starts (a purge of HORIZON
trading days at the boundary), then used to predict SPY rows in that
year. GARCH forecasts for SPY come from models.garch_forecast_series.
Both are scored against the same realized target on the same SPY dates.
"""
import numpy as np
import pandas as pd

from features import ALL_FEATURE_COLUMNS, DEFAULT_FEATURE_COLUMNS, HORIZON
from models import (train_lightgbm, garch_forecast_series,
                    egarch_forecast_series, gjr_garch_forecast_series)


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def qlike(y_true, y_pred):
    """QLIKE loss using variances (annualized variance on both sides)."""
    rv_var = np.asarray(y_true, dtype=float) ** 2
    fc_var = np.asarray(y_pred, dtype=float) ** 2
    return float(np.mean(np.log(fc_var) + rv_var / fc_var))


def score(y_true, y_pred):
    return {"rmse": rmse(y_true, y_pred), "mae": mae(y_true, y_pred),
            "qlike": qlike(y_true, y_pred), "n": int(len(y_true))}


def walk_forward_lightgbm(dataset, primary="SPY", test_start="2020-01-01",
                          feature_columns=None):
    """Return (predictions Series for the primary ticker, importances)."""
    cols = list(feature_columns) if feature_columns is not None else list(DEFAULT_FEATURE_COLUMNS)
    data = dataset.dropna(subset=cols + ["target_rv_21"]).copy()
    test_years = sorted(data.loc[data.index >= test_start].index.year.unique())
    preds = {}
    importances = {}
    for year in test_years:
        block_start = pd.Timestamp(year=year, month=1, day=1)
        block_end = pd.Timestamp(year=year, month=12, day=31)
        # Purge: a training row at date t uses returns up to t+HORIZON,
        # so the last usable training date is HORIZON trading days
        # before the block. Approximated on the pooled trading calendar.
        calendar = data.index.unique().sort_values()
        pos = calendar.searchsorted(block_start)
        cutoff_pos = max(0, pos - HORIZON - 1)
        cutoff = calendar[cutoff_pos]
        train = data.loc[(data.index <= cutoff)]
        test = data.loc[(data.index >= block_start) & (data.index <= block_end)
                        & (data["ticker"] == primary)]
        if test.empty or len(train) < 500:
            continue
        model = train_lightgbm(train, feature_columns=cols)
        p = model.predict(test[cols])
        for d, v in zip(test.index, p):
            preds[d] = float(v)
        importances[str(year)] = dict(zip(cols,
                                          model.feature_importances_.tolist()))
    pred_series = pd.Series(preds).sort_index()
    avg_importance = pd.DataFrame(importances).mean(axis=1).sort_values(ascending=False)
    return pred_series, avg_importance


def run_backtest(dataset, spy_returns, test_start="2020-01-01"):
    lgb_pred, importance = walk_forward_lightgbm(dataset, "SPY", test_start)
    from tuning import walk_forward_tuned  # local import: tuning uses score helpers from here
    tuned_pred, tuned_chosen, tuned_val = walk_forward_tuned(
        dataset, "SPY", test_start)
    spy = dataset.loc[dataset["ticker"] == "SPY"]
    target = spy["target_rv_21"]
    garch_pred = garch_forecast_series(spy_returns, lgb_pred.index)
    egarch_pred = egarch_forecast_series(spy_returns, lgb_pred.index)
    gjr_pred = gjr_garch_forecast_series(spy_returns, lgb_pred.index)
    aligned = pd.DataFrame({
        "realized": target.reindex(lgb_pred.index),
        "lightgbm": lgb_pred,
        "lightgbm_tuned": tuned_pred,
        "garch": garch_pred,
        "egarch": egarch_pred,
        "gjr_garch": gjr_pred,
    }).dropna()
    results = {
        "test_start": str(aligned.index.min().date()),
        "test_end": str(aligned.index.max().date()),
        "lightgbm": score(aligned["realized"], aligned["lightgbm"]),
        "lightgbm_tuned": score(aligned["realized"], aligned["lightgbm_tuned"]),
        "lightgbm_tuned_params_by_year": tuned_chosen,
        "lightgbm_tuned_val_rmse_by_year": tuned_val,
        "garch": score(aligned["realized"], aligned["garch"]),
        "egarch": score(aligned["realized"], aligned["egarch"]),
        "gjr_garch": score(aligned["realized"], aligned["gjr_garch"]),
    }
    return aligned, results, importance
