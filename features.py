"""Feature engineering for next 21 trading day realized volatility.

Every feature at date t is computed from prices and volume up to and
including date t only. The target at date t is the realized volatility of
daily returns over t+1 to t+21, annualized. There is no lookahead: the
target column is the only column that touches future data, and the
backtest purges training rows whose target window overlaps the test block.
"""
import numpy as np
import pandas as pd

TRADING_DAYS = 252
HORIZON = 21

FEATURE_COLUMNS = [
    "rv_5", "rv_10", "rv_21", "rv_63",
    "ret_mean_5", "ret_mean_21", "ret_std_10",
    "sq_ret_mean_21", "abs_ret_mean_21",
    "parkinson_21", "range_mean_21",
    "garman_klass_21", "ret_skew_21", "ret_kurt_21",
    "volume_change_5", "volume_mean_ratio_21",
    "dow",
]

# Cross sectional features are built in build_dataset from the pooled
# frame: for each date they use every ticker's trailing features on that
# same date, which are themselves computed from data up to that date
# only, so they carry no lookahead either.
CROSS_SECTIONAL_COLUMNS = [
    "cs_median_rv_21", "rv21_rel_cs_median", "rv21_minus_cs_median",
]

ALL_FEATURE_COLUMNS = FEATURE_COLUMNS + CROSS_SECTIONAL_COLUMNS

# Columns added in backlog 2 (2026-12-22). The backlog 5 ablation
# (2026-12-23, results/ablation.json) tested each group alone and in
# combination on the same walk forward basis: every added group made
# SPY RMSE worse on its own, and removing any single group from the
# full set did not recover v1 either. Decision: the default model
# feature set reverts to the v1 columns below. All expanded columns
# are still computed by build_features and build_dataset, and the
# full set stays available as ALL_FEATURE_COLUMNS for explicit
# comparison runs (ablation.py).
EXPANSION_GROUPS = {
    "cross_sectional": list(CROSS_SECTIONAL_COLUMNS),
    "skew_kurt": ["ret_skew_21", "ret_kurt_21"],
    "garman_klass": ["garman_klass_21"],
}
EXPANSION_COLUMNS = [c for cols in EXPANSION_GROUPS.values() for c in cols]
V1_FEATURE_COLUMNS = [c for c in ALL_FEATURE_COLUMNS
                      if c not in EXPANSION_COLUMNS]
DEFAULT_FEATURE_COLUMNS = list(V1_FEATURE_COLUMNS)


def daily_returns(close):
    return close.pct_change()


def realized_vol(returns, window):
    """Annualized realized volatility over a trailing window."""
    return returns.rolling(window).std() * np.sqrt(TRADING_DAYS)


def future_realized_vol(returns, horizon=HORIZON):
    """Annualized realized vol of returns over the next `horizon` days.

    rolling(horizon).std() at index t+horizon covers returns
    t+1 .. t+horizon, so shifting back by horizon aligns it to t.
    """
    return returns.rolling(horizon).std().shift(-horizon) * np.sqrt(TRADING_DAYS)


def parkinson_daily(high, low):
    """Daily Parkinson range based variance estimate (not annualized)."""
    return (np.log(high / low) ** 2) / (4.0 * np.log(2.0))


def garman_klass_daily(open_, high, low, close):
    """Daily Garman Klass variance estimate (not annualized).

    0.5 * log(H/L)^2 - (2 log 2 - 1) * log(C/O)^2. The raw estimator can
    be slightly negative on quiet days; it is floored at zero, which is
    the standard practical treatment.
    """
    gk = (0.5 * np.log(high / low) ** 2
          - (2.0 * np.log(2.0) - 1.0) * np.log(close / open_) ** 2)
    return gk.clip(lower=0.0)


def build_features(df):
    """Build the feature frame and target for one ticker OHLCV frame."""
    out = pd.DataFrame(index=df.index)
    close = df["Close"]
    ret = daily_returns(close)
    out["ret"] = ret
    out["rv_5"] = realized_vol(ret, 5)
    out["rv_10"] = realized_vol(ret, 10)
    out["rv_21"] = realized_vol(ret, 21)
    out["rv_63"] = realized_vol(ret, 63)
    out["ret_mean_5"] = ret.rolling(5).mean()
    out["ret_mean_21"] = ret.rolling(21).mean()
    out["ret_std_10"] = ret.rolling(10).std()
    out["sq_ret_mean_21"] = (ret ** 2).rolling(21).mean()
    out["abs_ret_mean_21"] = ret.abs().rolling(21).mean()
    park = parkinson_daily(df["High"], df["Low"])
    out["parkinson_21"] = np.sqrt(park.rolling(21).mean() * TRADING_DAYS)
    out["range_mean_21"] = (np.log(df["High"] / df["Low"])).rolling(21).mean()
    gk = garman_klass_daily(df["Open"], df["High"], df["Low"], close)
    out["garman_klass_21"] = np.sqrt(gk.rolling(21).mean() * TRADING_DAYS)
    out["ret_skew_21"] = ret.rolling(21).skew()
    out["ret_kurt_21"] = ret.rolling(21).kurt()
    vol = df["Volume"].astype(float)
    out["volume_change_5"] = vol.rolling(5).mean().pct_change()
    out["volume_mean_ratio_21"] = vol / vol.rolling(21).mean()
    out["dow"] = df.index.day_of_week if hasattr(df.index, "day_of_week") else df.index.dayofweek
    out["target_rv_21"] = future_realized_vol(ret)
    return out


def build_dataset(frames):
    """Build one pooled dataset with a ticker column from OHLCV frames.

    Adds the cross sectional columns: for each date, the median rv_21
    across the tickers present that date, and each ticker's rv_21
    relative to and minus that median. Every input is a trailing feature
    of that same date, so the cross sectional columns at date t use no
    information after t.
    """
    parts = []
    for ticker, df in frames.items():
        f = build_features(df)
        f["ticker"] = ticker
        parts.append(f)
    pooled = pd.concat(parts).sort_index()
    pooled["cs_median_rv_21"] = pooled.groupby(level=0)["rv_21"].transform("median")
    pooled["rv21_rel_cs_median"] = pooled["rv_21"] / pooled["cs_median_rv_21"]
    pooled["rv21_minus_cs_median"] = pooled["rv_21"] - pooled["cs_median_rv_21"]
    return pooled
