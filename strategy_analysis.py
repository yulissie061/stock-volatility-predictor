"""Backlog 6: turnover constraint and transaction cost sensitivity.

Uses the saved walk forward LightGBM forecasts in
results/spy_forecasts.csv (same forecasts as results/strategy.json, no
model retraining) and the cached SPY prices. Evaluates a pre declared
grid and writes results/strategy_sensitivity.json and .csv.

Grid, declared before the run in OPTIMIZATION_LOG.md:
- Variants: baseline (no constraint), daily turnover cap 0.25,
  rebalance band 0.10, cap 0.25 plus band 0.10.
- Costs per unit turnover: 0, 1, 5, 10, 25 basis points.
Every cell reports annualized return, vol, Sharpe, max drawdown,
total and mean daily turnover, and rebalance days, all measured.
"""
import json
import os

import pandas as pd

from data import download_all, PRIMARY
from features import daily_returns
from strategy import run_strategy

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

VARIANTS = {
    "baseline": {},
    "cap_0.25": {"max_daily_turnover": 0.25},
    "band_0.10": {"rebalance_band": 0.10},
    "cap_0.25_band_0.10": {"max_daily_turnover": 0.25, "rebalance_band": 0.10},
}
COSTS_BPS = [0, 1, 5, 10, 25]


def run_grid(spy_returns, forecast):
    rows = []
    for name, kwargs in VARIANTS.items():
        for bps in COSTS_BPS:
            _, res = run_strategy(spy_returns, forecast,
                                  cost_per_turnover=bps / 10000.0, **kwargs)
            s = res["strategy"]
            rows.append({
                "variant": name,
                "cost_bps": bps,
                "annualized_return": s["annualized_return"],
                "annualized_vol": s["annualized_vol"],
                "sharpe": s["sharpe"],
                "max_drawdown": s["max_drawdown"],
                "total_return": s["total_return"],
                "total_turnover": res["total_turnover"],
                "mean_daily_turnover": res["mean_daily_turnover"],
                "max_daily_turnover_observed": res["max_daily_turnover_observed"],
                "n_rebalance_days": res["n_rebalance_days"],
                "mean_position": res["mean_position"],
                "n_days": s["n_days"],
                "period_start": res["period_start"],
                "period_end": res["period_end"],
            })
    return pd.DataFrame(rows)


def main():
    frames = download_all()
    spy_returns = daily_returns(frames[PRIMARY]["Close"])
    fc = pd.read_csv(os.path.join(RESULTS, "spy_forecasts.csv"),
                     parse_dates=[0], index_col=0)["lightgbm"]
    grid = run_grid(spy_returns, fc)
    grid.to_csv(os.path.join(RESULTS, "strategy_sensitivity.csv"), index=False)
    out = {
        "note": ("Same walk forward LightGBM forecasts as the baseline "
                 "strategy; only position execution and cost assumptions "
                 "vary. Turnover constraints change when and how fast "
                 "the position moves, not the forecast."),
        "variants": VARIANTS,
        "costs_bps": COSTS_BPS,
        "rows": grid.to_dict(orient="records"),
    }
    with open(os.path.join(RESULTS, "strategy_sensitivity.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(grid.to_string(index=False))
    return grid


if __name__ == "__main__":
    main()
