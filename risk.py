"""Risk metrics for the volatility targeting strategy (backlog 7).

Computed on daily strategy and buy and hold returns from
results/strategy_daily.csv (the saved baseline run, 5 bps cost).
Conventions match strategy.py: risk free rate zero, 252 trading days.

- Historical VaR and CVaR (expected shortfall): empirical quantiles of
  the daily return distribution. VaR at level q is the loss exceeded
  on (1-q) of days; CVaR is the mean return on days at or beyond VaR.
  Reported as positive loss fractions alongside the signed quantile.
- Parametric VaR: normal approximation, mean minus z times std, for
  comparison with the historical figure. Fat tails show up as
  historical VaR above parametric VaR.
- Rolling Sharpe: trailing window Sharpe, annualized the same way as
  strategy.performance (mean times 252 over std times sqrt(252)).
- Drawdown detail: for the worst drawdown, the peak date, trough date,
  recovery date (first date the equity is back at the prior peak, or
  None if it has not recovered by the end of the sample), the depth,
  and durations in trading days.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

TRADING_DAYS = 252


def historical_var_cvar(daily_returns, level=0.95):
    """Empirical VaR and CVaR at the given confidence level.

    Returns signed quantiles (negative numbers are losses) plus the
    tail mean. CVaR averages every return at or below the VaR
    quantile, so it is always at most the VaR figure.
    """
    r = daily_returns.dropna()
    if len(r) < 20:
        raise ValueError("need at least 20 returns for VaR")
    if not 0.5 < level < 1.0:
        raise ValueError("level must be between 0.5 and 1.0")
    # method="lower": VaR is an actually observed day, no interpolation
    # between order statistics, so the tail below is a real set of days.
    var = float(r.quantile(1.0 - level, interpolation="lower"))
    tail = r[r <= var]
    cvar = float(tail.mean())
    return {"level": float(level), "var": var, "cvar": cvar,
            "n_tail_days": int(len(tail)), "n_days": int(len(r))}


def parametric_var(daily_returns, level=0.95):
    """Normal approximation VaR (signed, negative is a loss)."""
    r = daily_returns.dropna()
    if len(r) < 20:
        raise ValueError("need at least 20 returns for VaR")
    if not 0.5 < level < 1.0:
        raise ValueError("level must be between 0.5 and 1.0")
    z = float(norm.ppf(level))
    return float(r.mean() - z * r.std(ddof=1))


def rolling_sharpe(daily_returns, window=TRADING_DAYS):
    """Trailing window annualized Sharpe, risk free rate zero."""
    r = daily_returns.dropna()
    if window < 20:
        raise ValueError("window must be at least 20")
    mean = r.rolling(window).mean() * TRADING_DAYS
    vol = r.rolling(window).std() * np.sqrt(TRADING_DAYS)
    return (mean / vol).dropna()


def rolling_sharpe_summary(daily_returns, window=TRADING_DAYS):
    rs = rolling_sharpe(daily_returns, window=window)
    if rs.empty:
        raise ValueError("series shorter than the rolling window")
    return {"window": int(window), "n_windows": int(len(rs)),
            "last": float(rs.iloc[-1]), "mean": float(rs.mean()),
            "min": float(rs.min()), "max": float(rs.max()),
            "share_positive": float((rs > 0).mean()),
            "last_date": str(rs.index.max().date())}


def drawdown_detail(daily_returns):
    """Worst drawdown with peak, trough and recovery dates.

    Recovery is the first date after the trough on which cumulative
    equity is back at or above the pre drawdown peak. If the equity
    never recovers inside the sample, recovery_date is None and
    days_to_recover is None; days_under_water then runs to the last
    date of the sample.
    """
    r = daily_returns.dropna()
    equity = (1.0 + r).cumprod()
    running_peak = equity.cummax()
    dd = equity / running_peak - 1.0
    trough_date = dd.idxmin()
    depth = float(dd.loc[trough_date])
    peak_value = float(running_peak.loc[trough_date])
    peak_date = equity.loc[:trough_date][equity.loc[:trough_date]
                                         == peak_value].index.max()
    after = equity.loc[trough_date:]
    recovered = after[after >= peak_value - 1e-12]
    if len(recovered) > 0 and recovered.index[0] != trough_date:
        recovery_date = recovered.index[0]
    elif depth == 0.0:
        recovery_date = trough_date
    else:
        recovery_date = None
    dates = equity.index
    peak_pos = dates.get_loc(peak_date)
    trough_pos = dates.get_loc(trough_date)
    out = {"max_drawdown": depth,
           "peak_date": str(peak_date.date()),
           "trough_date": str(trough_date.date()),
           "recovery_date": (str(recovery_date.date())
                             if recovery_date is not None else None),
           "days_peak_to_trough": int(trough_pos - peak_pos)}
    if recovery_date is not None:
        rec_pos = dates.get_loc(recovery_date)
        out["days_to_recover"] = int(rec_pos - trough_pos)
        out["days_under_water"] = int(rec_pos - peak_pos)
    else:
        out["days_to_recover"] = None
        out["days_under_water"] = int(len(dates) - 1 - peak_pos)
    return out


def risk_report(strategy_returns, buy_hold_returns):
    """Full risk block for both return series."""
    report = {}
    for name, rets in (("strategy", strategy_returns),
                       ("buy_and_hold", buy_hold_returns)):
        block = {}
        for level in (0.95, 0.99):
            key = f"var_{int(level * 100)}"
            block[key] = historical_var_cvar(rets, level)
            block[key]["parametric_var"] = parametric_var(rets, level)
        block["rolling_sharpe_252"] = rolling_sharpe_summary(rets)
        block["drawdown"] = drawdown_detail(rets)
        report[name] = block
    return report
