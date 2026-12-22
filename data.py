"""Download daily OHLCV for US listed equities and ETFs via yfinance.

Universe is US listings only (NYSE and Nasdaq), priced in USD, on the US
trading calendar. SPY is the primary instrument. Data is cached as one CSV
per ticker under data/ so later runs are reproducible offline.
"""
import json
import os
from datetime import date

import pandas as pd
import yfinance as yf

TICKERS = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "JPM"]
PRIMARY = "SPY"
START = "2015-01-01"
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


import hashlib

import numpy as np

REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
# A single day absolute log return above this is flagged, not dropped: it is
# either a genuine crash or a split or data error that a human should see.
EXTREME_MOVE = 0.35


def validate_frame(df, ticker="", calendar=None):
    """Validate one cached OHLCV frame. Returns a report dict.

    Checks: required columns, no NaN prices, strictly increasing unique
    dates, OHLC ordering (High >= max(Open, Close), Low <= min(Open,
    Close)), positive prices, non negative volume, trading days present in
    the reference calendar but missing here, and extreme single day moves
    that may be unadjusted corporate actions or bad ticks.
    """
    issues = []
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        issues.append(f"missing columns: {missing_cols}")
        return {"ticker": ticker, "rows": int(len(df)), "ok": False,
                "issues": issues, "missing_trading_days": [],
                "extreme_moves": []}
    if not df.index.is_monotonic_increasing:
        issues.append("index is not strictly increasing")
    if df.index.has_duplicates:
        issues.append("duplicate dates in index")
    nan_prices = int(df[REQUIRED_COLUMNS[:4]].isna().sum().sum())
    if nan_prices:
        issues.append(f"{nan_prices} NaN values in price columns")
    bad_ohlc = int(((df["High"] < df[["Open", "Close"]].max(axis=1)) |
                    (df["Low"] > df[["Open", "Close"]].min(axis=1))).sum())
    if bad_ohlc:
        issues.append(f"{bad_ohlc} rows violate OHLC ordering")
    if (df[REQUIRED_COLUMNS[:4]] <= 0).any().any():
        issues.append("non positive prices present")
    if (df["Volume"] < 0).any():
        issues.append("negative volume present")
    missing_days = []
    if calendar is not None:
        cal = pd.DatetimeIndex(calendar)
        in_range = cal[(cal >= df.index.min()) & (cal <= df.index.max())]
        missing_days = [str(d.date()) for d in in_range.difference(df.index)]
        if missing_days:
            issues.append(f"{len(missing_days)} calendar trading days missing")
    extreme = []
    log_ret = np.log(df["Close"]).diff().abs()
    for d in log_ret[log_ret > EXTREME_MOVE].index:
        extreme.append(str(d.date()))
    if extreme:
        issues.append(f"{len(extreme)} extreme single day moves above "
                      f"{EXTREME_MOVE:.0%} log return (check corporate actions)")
    return {"ticker": ticker, "rows": int(len(df)),
            "ok": not issues, "issues": issues,
            "missing_trading_days": missing_days, "extreme_moves": extreme}


def validate_cache(data_dir=DATA_DIR):
    """Validate every cached CSV and record SHA256 checksums.

    Uses SPY dates as the reference trading calendar. Returns a dict of
    ticker to validation report, plus a top level ok flag. Writes
    data/validation.json so a later run can prove the cache did not change
    silently (checksum mismatch means the file was edited or corrupted).
    """
    frames = {}
    for ticker in TICKERS:
        path = os.path.join(data_dir, f"{ticker}.csv")
        if not os.path.exists(path):
            frames[ticker] = {"ticker": ticker, "rows": 0, "ok": False,
                              "issues": ["cache file missing"],
                              "missing_trading_days": [], "extreme_moves": []}
            continue
        frames[ticker] = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    calendar = frames[PRIMARY].index if PRIMARY in frames and isinstance(frames.get(PRIMARY), pd.DataFrame) else None
    report = {"tickers": {}, "ok": True}
    for ticker in TICKERS:
        item = frames[ticker]
        if not isinstance(item, pd.DataFrame):
            report["tickers"][ticker] = item
            report["ok"] = False
            continue
        rep = validate_frame(item, ticker=ticker, calendar=calendar)
        with open(os.path.join(data_dir, f"{ticker}.csv"), "rb") as f:
            rep["sha256"] = hashlib.sha256(f.read()).hexdigest()
        report["tickers"][ticker] = rep
        report["ok"] = report["ok"] and rep["ok"]
    with open(os.path.join(data_dir, "validation.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


def download_all(start=START, end=None, data_dir=DATA_DIR, force=False):
    """Download (or load from cache) daily OHLCV for every ticker.

    Returns a dict of ticker to DataFrame with columns
    Open, High, Low, Close, Volume and a DatetimeIndex.
    Also writes data/download_info.json with the exact download date and
    the per ticker date range actually obtained.
    """
    os.makedirs(data_dir, exist_ok=True)
    frames = {}
    info = {"download_date": str(date.today()), "requested_start": start,
            "requested_end": end or "latest available", "tickers": {}}
    for ticker in TICKERS:
        path = os.path.join(data_dir, f"{ticker}.csv")
        if os.path.exists(path) and not force:
            df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
        else:
            raw = yf.download(ticker, start=start, end=end, auto_adjust=False,
                              progress=False)
            if raw.empty:
                raise RuntimeError(f"yfinance returned no data for {ticker}")
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            df = raw[["Open", "High", "Low", "Close", "Adj Close", "Volume"]].copy()
            df.index.name = "Date"
            df.to_csv(path)
        frames[ticker] = df
        info["tickers"][ticker] = {
            "first_date": str(df.index.min().date()),
            "last_date": str(df.index.max().date()),
            "rows": int(len(df)),
        }
    with open(os.path.join(data_dir, "download_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    return frames


if __name__ == "__main__":
    frames = download_all(force=True)
    for t, df in frames.items():
        print(t, len(df), df.index.min().date(), df.index.max().date())
