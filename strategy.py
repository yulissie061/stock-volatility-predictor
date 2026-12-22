"""Volatility targeting strategy on SPY driven by LightGBM forecasts.

Position rule: at the close of day s, position for day s+1 is
target_vol / forecast_vol(s), clipped to [0, 1.5], where forecast_vol(s)
is the LightGBM forecast made at s for the next 21 trading days. Only
forecasts available at s are used. Transaction cost assumption: 5 basis
points (0.0005) per unit of turnover, charged on the day the new
position takes effect. Risk free rate is assumed to be zero for the
Sharpe ratio. Returns are SPY price returns (dividends excluded, since
the Close series is unadjusted); buy and hold is scored on the same
series over the same days, so the comparison is like for like.
"""
import numpy as np
import pandas as pd

TARGET_VOL = 0.15
MAX_LEVERAGE = 1.5
COST_PER_TURNOVER = 0.0005
TRADING_DAYS = 252


def performance(daily_returns):
    r = daily_returns.dropna()
    ann_return = float(r.mean() * TRADING_DAYS)
    ann_vol = float(r.std() * np.sqrt(TRADING_DAYS))
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0.0
    equity = (1.0 + r).cumprod()
    max_dd = float((equity / equity.cummax() - 1.0).min())
    return {"annualized_return": ann_return, "annualized_vol": ann_vol,
            "sharpe": float(sharpe), "max_drawdown": max_dd,
            "total_return": float(equity.iloc[-1] - 1.0),
            "n_days": int(len(r))}


def run_strategy(spy_returns, forecast):
    """forecast: LightGBM annualized vol forecasts indexed by date made."""
    df = pd.DataFrame({"ret": spy_returns, "fc": forecast}).dropna()
    raw_pos = (TARGET_VOL / df["fc"]).clip(lower=0.0, upper=MAX_LEVERAGE)
    # Position decided at close of day s earns the return of day s+1.
    position = raw_pos.shift(1)
    turnover = position.diff().abs().fillna(position.abs())
    strat_ret = position * df["ret"] - COST_PER_TURNOVER * turnover
    out = pd.DataFrame({
        "strategy_return": strat_ret,
        "buy_hold_return": df["ret"],
        "position": position,
    }).dropna()
    results = {
        "target_vol": TARGET_VOL,
        "max_leverage": MAX_LEVERAGE,
        "cost_per_unit_turnover": COST_PER_TURNOVER,
        "period_start": str(out.index.min().date()),
        "period_end": str(out.index.max().date()),
        "strategy": performance(out["strategy_return"]),
        "buy_and_hold": performance(out["buy_hold_return"]),
        "mean_position": float(out["position"].mean()),
    }
    out["strategy_equity"] = (1.0 + out["strategy_return"]).cumprod()
    out["buy_hold_equity"] = (1.0 + out["buy_hold_return"]).cumprod()
    return out, results
