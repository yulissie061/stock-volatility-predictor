"""Backlog 7 runner: risk metrics on the saved baseline strategy run.

Reads results/strategy_daily.csv (written by report.py, baseline
parameters, 5 bps cost), computes the risk block from risk.py for the
strategy and for buy and hold SPY, and writes results/risk_metrics.json.
No model retraining and no change to the baseline strategy results.
"""
import json
import os

import pandas as pd

from risk import risk_report

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def main():
    daily = pd.read_csv(os.path.join(RESULTS, "strategy_daily.csv"),
                        index_col=0, parse_dates=True)
    with open(os.path.join(RESULTS, "strategy.json")) as f:
        strat_meta = json.load(f)
    report = risk_report(daily["strategy_return"],
                         daily["buy_hold_return"])
    out = {"source": "results/strategy_daily.csv",
           "period_start": strat_meta["period_start"],
           "period_end": strat_meta["period_end"],
           "cost_per_unit_turnover": strat_meta["cost_per_unit_turnover"],
           "note": ("Daily historical VaR and CVaR are empirical "
                    "quantiles of the test period daily returns; "
                    "rolling Sharpe uses a 252 trading day window and "
                    "a zero risk free rate, matching strategy.py."),
           **report}
    path = os.path.join(RESULTS, "risk_metrics.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
