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
    "volume_change_5", "volume_mean_ratio_21",
    "dow",
]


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
    vol = df["Volume"].astype(float)
    out["volume_change_5"] = vol.rolling(5).mean().pct_change()
    out["volume_mean_ratio_21"] = vol / vol.rolling(21).mean()
    out["dow"] = df.index.day_of_week if hasattr(df.index, "day_of_week") else df.index.dayofweek
    out["target_rv_21"] = future_realized_vol(ret)
    return out


def build_dataset(frames):
    """Build one pooled dataset with a ticker column from OHLCV frames."""
    parts = []
    for ticker, df in frames.items():
        f = build_features(df)
        f["ticker"] = ticker
        parts.append(f)
    return pd.concat(parts).sort_index()
