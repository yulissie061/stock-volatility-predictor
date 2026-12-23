"""Latest volatility forecast from the most recent completed close.

Trains the pooled LightGBM only on rows whose target (realized vol over
the next 21 trading days) is fully known by the as_of close, then
forecasts the next 21 trading days of annualized realized volatility for
every ticker in the universe, alongside a GARCH(1,1) forecast fit on
returns up to and including the as_of close.

These are forecasts of volatility magnitude, not of price direction.
No intraday data from the day after as_of is used anywhere: the cached
daily bars end exactly at as_of.
"""
import json
import os
from datetime import date

import numpy as np
import pandas as pd
from arch import arch_model

from data import TICKERS, PRIMARY, DATA_DIR, download_all
from features import (DEFAULT_FEATURE_COLUMNS,
                      HORIZON, TRADING_DAYS, build_dataset)
from models import train_lightgbm
from strategy import TARGET_VOL, MAX_LEVERAGE

AS_OF = pd.Timestamp("2026-12-21")

# Final model parameters: the modal winning combination from the
# walk forward tuning in tuning.py rerun on the v1 feature set
# (2026-12-23, backlog 5). That combination (2023 and 2024 folds) is
# num_leaves 15, learning_rate 0.03, min_child_samples 20,
# colsample_bytree 1.0. The tuned walk forward test metrics on the
# v1 set are in results/metrics.json under lightgbm_tuned.
FINAL_PARAMS = dict(num_leaves=15, learning_rate=0.03,
                    min_child_samples=20, colsample_bytree=1.0)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
GARCH_WINDOW = 1000


def load_frames():
    """Load cached OHLCV; refresh only if a cache does not end at AS_OF.

    Returns (frames, note). The note records whether a refresh happened
    so the output files state exactly which data the forecast used.
    """
    frames = download_all()
    stale = [t for t in TICKERS if frames[t].index.max() != AS_OF]
    if stale:
        frames = download_all(force=True)
        still = [t for t in TICKERS if frames[t].index.max() != AS_OF]
        if still:
            raise RuntimeError(
                f"cache for {still} does not end at {AS_OF.date()} even "
                "after a refresh; refusing to forecast from other dates")
        note = (f"Cache for {stale} did not end at {AS_OF.date()}, so the "
                "data was refreshed via data.py before forecasting.")
    else:
        note = (f"Cached data already ended at {AS_OF.date()} for all "
                f"{len(TICKERS)} tickers; no refresh was needed.")
    return frames, note


def training_cutoff(index):
    """Last usable training date for one ticker's trading calendar.

    A row at date t has target equal to realized vol over t+1..t+HORIZON,
    so its target is fully known by AS_OF only when t sits at least
    HORIZON trading days before AS_OF in that ticker's own calendar.
    """
    pos = index.get_loc(AS_OF)
    return index[pos - HORIZON]


def garch_latest_forecast(returns, window=GARCH_WINDOW):
    """GARCH(1,1) annualized vol forecast fit through AS_OF inclusive.

    Same scaling as models.garch_forecast_series: fit on daily returns in
    percent, average the 21 analytic daily variance forecasts, convert
    back to decimal variance, annualize with TRADING_DAYS.
    """
    hist = returns.loc[:AS_OF].dropna().tail(window)
    am = arch_model(hist * 100.0, mean="Zero", vol="Garch", p=1, q=1)
    res = am.fit(disp="off")
    fc = res.forecast(horizon=HORIZON, reindex=False)
    daily_var_pct = fc.variance.values[-1]
    return float(np.sqrt(daily_var_pct.mean() / 100.0 ** 2 * TRADING_DAYS))


def _direction_label(diff_pp):
    if diff_pp > 1.0:
        return "up"
    if diff_pp < -1.0:
        return "down"
    return "flat"


def build_latest_forecast(frames=None):
    """Build the latest forecast table. Returns (table, meta).

    table: one row per ticker with the as_of close, the as_of daily
    return, trailing realized vol, the LightGBM and GARCH forecasts of
    next 21 trading day annualized realized vol, the LightGBM minus
    trailing difference in percentage points with an up/down/flat label,
    and (SPY only) the vol target strategy position the LightGBM
    forecast implies. meta: run metadata including per ticker training
    cutoffs so tests can verify the purge.
    """
    data_note = None
    if frames is None:
        frames, data_note = load_frames()

    # Pooled dataset including the cross sectional features, which are
    # computed per date across tickers inside build_dataset.
    pooled_all = build_dataset(frames)
    feat_frames = {t: pooled_all.loc[pooled_all["ticker"] == t]
                   for t in TICKERS}

    # Pooled training set: per ticker, rows dated on or before that
    # ticker's purge cutoff, with features and target fully observed.
    train_parts = []
    cutoffs = {}
    for t in TICKERS:
        f = feat_frames[t]
        cutoff = training_cutoff(frames[t].index)
        cutoffs[t] = str(cutoff.date())
        train_parts.append(f.loc[f.index <= cutoff])
    pooled = pd.concat(train_parts).sort_index()
    train = pooled.dropna(subset=DEFAULT_FEATURE_COLUMNS + ["target_rv_21"])
    model = train_lightgbm(train, params=FINAL_PARAMS)

    future_days = pd.bdate_range(AS_OF + pd.Timedelta(days=1),
                                 periods=HORIZON)
    horizon_end = future_days[-1]

    rows = []
    for t in TICKERS:
        f = feat_frames[t]
        latest = f.loc[AS_OF]
        if latest[DEFAULT_FEATURE_COLUMNS].isna().any():
            raise RuntimeError(f"latest feature row for {t} has NaNs")
        lgbm_fc = float(model.predict(
            latest[DEFAULT_FEATURE_COLUMNS].to_frame().T.astype(float))[0])
        garch_fc = garch_latest_forecast(f["ret"])
        trailing = float(latest["rv_21"])
        # Difference is taken between the published (rounded) percent
        # values so the table is internally consistent to the last digit.
        diff_pp = round(lgbm_fc * 100.0, 4) - round(trailing * 100.0, 4)
        row = {
            "as_of": str(AS_OF.date()),
            "forecast_horizon": (
                f"next {HORIZON} trading days "
                f"({future_days[0].date()} to approximately "
                f"{horizon_end.date()})"),
            "ticker": t,
            "last_close": round(float(frames[t].loc[AS_OF, "Close"]), 4),
            "daily_return_pct": round(float(latest["ret"]) * 100.0, 4),
            "trailing_rv_21_pct": round(trailing * 100.0, 4),
            "lightgbm_forecast_vol_pct": round(lgbm_fc * 100.0, 4),
            "garch_forecast_vol_pct": round(garch_fc * 100.0, 4),
            "diff_vs_trailing_pp": round(diff_pp, 4),
            "vol_direction": _direction_label(diff_pp),
            "spy_strategy_position": None,
        }
        if t == PRIMARY:
            row["spy_strategy_position"] = round(float(np.clip(
                TARGET_VOL / lgbm_fc, 0.0, MAX_LEVERAGE)), 4)
        rows.append(row)
    table = pd.DataFrame(rows)

    meta = {
        "as_of": str(AS_OF.date()),
        "forecast_horizon": table["forecast_horizon"].iloc[0],
        "horizon_trading_days": HORIZON,
        "horizon_end_approx": str(horizon_end.date()),
        "generated_on": str(date.today()),
        "data_note": data_note or (
            f"Frames supplied by caller; expected to end at "
            f"{AS_OF.date()}."),
        "model_params": FINAL_PARAMS,
        "feature_columns": DEFAULT_FEATURE_COLUMNS,
        "training": {
            "rows": int(len(train)),
            "cutoff_by_ticker": cutoffs,
            "purge": (
                f"Training rows are dated at least {HORIZON} trading "
                f"days before {AS_OF.date()} in each ticker's own "
                "calendar, so every training target window ends on or "
                "before the as_of close."),
        },
        "note": (
            "Forecasts are of volatility magnitude (annualized realized "
            "volatility over the next 21 trading days), not of price "
            "direction. No price up or down prediction is made."),
    }
    return table, meta


def main():
    table, meta = build_latest_forecast()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = dict(meta)
    records = table.to_dict(orient="records")
    for rec in records:  # NaN is not valid JSON; use null instead.
        for key, val in rec.items():
            if isinstance(val, float) and np.isnan(val):
                rec[key] = None
    out["forecasts"] = records
    with open(os.path.join(RESULTS_DIR, "latest_forecast.json"), "w") as f:
        json.dump(out, f, indent=2)
    table.to_csv(os.path.join(RESULTS_DIR, "latest_forecast.csv"),
                 index=False)
    print(table.to_string(index=False))
    print(f"\nAs of {meta['as_of']}; horizon: {meta['forecast_horizon']}")
    print(meta["data_note"])
    print(meta["note"])
    return table, meta


if __name__ == "__main__":
    main()
