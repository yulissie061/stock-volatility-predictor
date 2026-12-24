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

Backlog 6 additions (2026-12-24): optional turnover constraints on top
of the baseline rule, with the baseline as the default so every earlier
result reproduces exactly.
- max_daily_turnover: cap on the absolute position change on any one
  day. The position moves toward the desired level by at most this
  amount per day.
- rebalance_band: the position is left unchanged unless the desired
  level differs from the current position by at least this amount.
Either constraint can only reduce or delay trading, never increase the
position beyond the clipped desired level.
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


def apply_turnover_constraints(desired, max_daily_turnover=None,
                               rebalance_band=0.0):
    """Turn a desired position series into an executable one.

    Starts from a zero position (matching the baseline, whose first
    turnover charge is the full first position). On each day, if the
    gap to the desired level is smaller than rebalance_band the
    position is held; otherwise it moves toward the desired level,
    capped at max_daily_turnover when that is set.
    Returns (position Series, turnover Series).
    """
    if max_daily_turnover is not None and max_daily_turnover <= 0:
        raise ValueError("max_daily_turnover must be positive or None")
    if rebalance_band < 0:
        raise ValueError("rebalance_band must be non negative")
    positions = []
    turnovers = []
    current = 0.0
    started = False
    for want in desired:
        if pd.isna(want):
            positions.append(np.nan)
            turnovers.append(np.nan)
            continue
        gap = float(want) - current
        if started and abs(gap) < rebalance_band:
            new = current
        else:
            move = gap
            if max_daily_turnover is not None:
                move = float(np.clip(move, -max_daily_turnover,
                                     max_daily_turnover))
            new = current + move
        turnovers.append(abs(new - current) if started or True else 0.0)
        # First day: turnover is the full first position, as baseline.
        if not started:
            turnovers[-1] = abs(new)
        positions.append(new)
        current = new
        started = True
    idx = desired.index
    return (pd.Series(positions, index=idx),
            pd.Series(turnovers, index=idx))


def run_strategy(spy_returns, forecast, cost_per_turnover=COST_PER_TURNOVER,
                 max_daily_turnover=None, rebalance_band=0.0):
    """forecast: LightGBM annualized vol forecasts indexed by date made."""
    df = pd.DataFrame({"ret": spy_returns, "fc": forecast}).dropna()
    raw_pos = (TARGET_VOL / df["fc"]).clip(lower=0.0, upper=MAX_LEVERAGE)
    # Position decided at close of day s earns the return of day s+1.
    desired = raw_pos.shift(1)
    position, turnover = apply_turnover_constraints(
        desired, max_daily_turnover=max_daily_turnover,
        rebalance_band=rebalance_band)
    strat_ret = position * df["ret"] - cost_per_turnover * turnover
    out = pd.DataFrame({
        "strategy_return": strat_ret,
        "buy_hold_return": df["ret"],
        "position": position,
        "turnover": turnover,
    }).dropna()
    results = {
        "target_vol": TARGET_VOL,
        "max_leverage": MAX_LEVERAGE,
        "cost_per_unit_turnover": float(cost_per_turnover),
        "max_daily_turnover": max_daily_turnover,
        "rebalance_band": float(rebalance_band),
        "period_start": str(out.index.min().date()),
        "period_end": str(out.index.max().date()),
        "strategy": performance(out["strategy_return"]),
        "buy_and_hold": performance(out["buy_hold_return"]),
        "mean_position": float(out["position"].mean()),
        "total_turnover": float(out["turnover"].sum()),
        "mean_daily_turnover": float(out["turnover"].mean()),
        "max_daily_turnover_observed": float(out["turnover"].max()),
        "n_rebalance_days": int((out["turnover"] > 1e-12).sum()),
    }
    out["strategy_equity"] = (1.0 + out["strategy_return"]).cumprod()
    out["buy_hold_equity"] = (1.0 + out["buy_hold_return"]).cumprod()
    return out, results
