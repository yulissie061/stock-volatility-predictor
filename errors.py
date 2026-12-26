"""Error breakdown by ticker and by volatility regime (backlog 8).

Descriptive only: the same walk forward forecasts as the main
backtest, grouped two ways.

- By ticker: one pooled LightGBM model per test year (exactly the
  models the SPY backtest trains) predicts every ticker that year;
  GARCH(1,1) is fit per ticker on that ticker's own returns on the
  same basis as the SPY benchmark.
- By regime: rows grouped by trailing rv_21 at the forecast date
  (information available at t, no lookahead), split at the pooled
  test sample terciles into low, mid, and high. The thresholds are
  computed from the test sample and reported with the output; the
  grouping summarizes where errors fall and is never a model input.

Per group and per model: RMSE, MAE, QLIKE, bias (mean forecast minus
realized), mean realized vol, and n. Scoring helpers are the ones in
backtest.py, so a group covering the SPY LightGBM rows reproduces the
headline metrics exactly.
"""
import numpy as np
import pandas as pd

from backtest import score
from features import DEFAULT_FEATURE_COLUMNS, HORIZON
from models import garch_forecast_series, train_lightgbm

MODELS = ("lightgbm", "garch")


def group_scores(df, group_col, model_cols=MODELS):
    """Score each model within each value of group_col.

    df needs columns: realized, trailing_rv_21, the group column, and
    one forecast column per model. Rows with a NaN forecast for a
    model are dropped for that model only.
    """
    out = {}
    for key, grp in df.groupby(group_col):
        block = {"n_rows": int(len(grp)),
                 "mean_realized": float(grp["realized"].mean())}
        for m in model_cols:
            sub = grp.dropna(subset=[m])
            if sub.empty:
                block[m] = None
                continue
            s = score(sub["realized"], sub[m])
            s["bias"] = float(np.mean(sub[m] - sub["realized"]))
            s["mean_forecast"] = float(sub[m].mean())
            block[m] = s
        out[str(key)] = block
    return out


def regime_labels(trailing, thresholds=None):
    """Assign low, mid, high labels from trailing vol terciles.

    Returns (labels Series, thresholds dict). When thresholds are not
    given they are the 1/3 and 2/3 quantiles of the supplied series.
    A value equal to the lower threshold is low, equal to the upper
    threshold is mid.
    """
    t = trailing.dropna()
    if len(t) < 30:
        raise ValueError("need at least 30 trailing values for regimes")
    if thresholds is None:
        lo = float(t.quantile(1.0 / 3.0))
        hi = float(t.quantile(2.0 / 3.0))
        thresholds = {"low_max": lo, "mid_max": hi}
    lo, hi = thresholds["low_max"], thresholds["mid_max"]
    if not lo < hi:
        raise ValueError("regime thresholds must be increasing")
    labels = pd.Series(index=trailing.index, dtype=object)
    labels[trailing <= lo] = "low"
    labels[(trailing > lo) & (trailing <= hi)] = "mid"
    labels[trailing > hi] = "high"
    return labels, thresholds


def walk_forward_all_tickers(dataset, test_start="2020-01-01",
                             feature_columns=None):
    """Walk forward LightGBM forecasts for every ticker.

    Trains one pooled model per test year with the same purge as
    backtest.walk_forward_lightgbm, then predicts every ticker's rows
    in that year. Returns a DataFrame with date index and columns
    ticker, realized, lightgbm, trailing_rv_21.
    """
    cols = list(feature_columns) if feature_columns is not None \
        else list(DEFAULT_FEATURE_COLUMNS)
    data = dataset.dropna(subset=cols + ["target_rv_21"]).copy()
    test_years = sorted(data.loc[data.index >= test_start].index.year.unique())
    parts = []
    for year in test_years:
        block_start = pd.Timestamp(year=year, month=1, day=1)
        block_end = pd.Timestamp(year=year, month=12, day=31)
        calendar = data.index.unique().sort_values()
        pos = calendar.searchsorted(block_start)
        cutoff_pos = max(0, pos - HORIZON - 1)
        cutoff = calendar[cutoff_pos]
        train = data.loc[data.index <= cutoff]
        test = data.loc[(data.index >= block_start)
                        & (data.index <= block_end)]
        if test.empty or len(train) < 500:
            continue
        model = train_lightgbm(train, feature_columns=cols)
        part = pd.DataFrame({
            "ticker": test["ticker"].values,
            "realized": test["target_rv_21"].values,
            "lightgbm": model.predict(test[cols]),
            "trailing_rv_21": test["rv_21"].values,
        }, index=test.index)
        parts.append(part)
    if not parts:
        raise ValueError("no walk forward predictions produced")
    return pd.concat(parts).sort_index()


def add_garch(frame, frames_returns):
    """Add a per ticker GARCH(1,1) forecast column to the frame.

    frames_returns maps ticker to its daily return Series. The GARCH
    basis is models.garch_forecast_series, identical to the SPY
    benchmark: refit every HORIZON days on the trailing 1000 returns
    ending the day before each block.
    """
    out = frame.copy()
    out["garch"] = np.nan
    garch_col = out.columns.get_loc("garch")
    # The frame index holds dates repeated across tickers, so loc by
    # date would match other tickers' rows; assign by position.
    for ticker, grp in out.groupby("ticker"):
        preds = garch_forecast_series(frames_returns[ticker], grp.index)
        positions = np.flatnonzero((out["ticker"] == ticker).values)
        assert len(positions) == len(grp)
        out.iloc[positions, garch_col] = \
            preds.reindex(grp.index).values
    return out


def error_breakdown(frame):
    """Full breakdown dict from a frame with garch added."""
    labels, thresholds = regime_labels(frame["trailing_rv_21"])
    frame = frame.copy()
    frame["regime"] = labels
    overall = {}
    for m in MODELS:
        sub = frame.dropna(subset=[m])
        s = score(sub["realized"], sub[m])
        s["bias"] = float(np.mean(sub[m] - sub["realized"]))
        s["mean_forecast"] = float(sub[m].mean())
        overall[m] = s
    return {
        "test_start": str(frame.index.min().date()),
        "test_end": str(frame.index.max().date()),
        "n_rows": int(len(frame)),
        "tickers": sorted(frame["ticker"].unique().tolist()),
        "regime_basis": ("trailing rv_21 at the forecast date, pooled "
                         "test sample terciles; descriptive grouping "
                         "only, never a model input"),
        "regime_thresholds": thresholds,
        "overall": overall,
        "by_ticker": group_scores(frame, "ticker"),
        "by_regime": group_scores(frame, "regime"),
        "by_ticker_and_regime": {
            t: group_scores(g, "regime")
            for t, g in frame.groupby("ticker")},
    }, frame
