"""End to end pipeline: data, features, backtest, strategy, charts.

Writes results/metrics.json, results/strategy.json, results/data_info.json
and three PNG charts into results/. Run with the project venv python.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data import download_all, PRIMARY
from features import build_dataset, daily_returns
from backtest import run_backtest
from strategy import run_strategy

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
TEST_START = "2020-01-01"


def main():
    os.makedirs(RESULTS, exist_ok=True)
    frames = download_all()
    dataset = build_dataset(frames)
    spy_close = frames[PRIMARY]["Close"]
    spy_returns = daily_returns(spy_close)

    aligned, metrics, importance = run_backtest(dataset, spy_returns, TEST_START)
    metrics["primary_ticker"] = PRIMARY
    metrics["universe"] = sorted(frames.keys())
    with open(os.path.join(RESULTS, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    aligned.to_csv(os.path.join(RESULTS, "spy_forecasts.csv"))

    strat_daily, strat_results = run_strategy(spy_returns, aligned["lightgbm"])
    with open(os.path.join(RESULTS, "strategy.json"), "w") as f:
        json.dump(strat_results, f, indent=2)
    strat_daily.to_csv(os.path.join(RESULTS, "strategy_daily.csv"))

    with open(os.path.join(HERE, "data", "download_info.json")) as f:
        data_info = json.load(f)
    data_info["test_period"] = {"start": metrics["test_start"],
                                "end": metrics["test_end"]}
    with open(os.path.join(RESULTS, "data_info.json"), "w") as f:
        json.dump(data_info, f, indent=2)

    importance.to_csv(os.path.join(RESULTS, "feature_importance.csv"))

    # Chart 1: realized vs forecasts
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(aligned.index, aligned["realized"] * 100, label="Realized vol (next 21d)", lw=1.2)
    ax.plot(aligned.index, aligned["lightgbm"] * 100, label="LightGBM forecast", lw=1.0)
    ax.plot(aligned.index, aligned["garch"] * 100, label="GARCH(1,1) forecast", lw=1.0)
    ax.plot(aligned.index, aligned["egarch"] * 100, label="EGARCH forecast", lw=0.8)
    ax.plot(aligned.index, aligned["gjr_garch"] * 100, label="GJR-GARCH forecast", lw=0.8)
    ax.set_ylabel("Annualized volatility (%)")
    ax.set_title("SPY realized volatility vs model forecasts, test period")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "chart_forecasts.png"), dpi=130)
    plt.close(fig)

    # Chart 2: strategy vs buy and hold
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(strat_daily.index, strat_daily["strategy_equity"], label="Vol targeting strategy", lw=1.2)
    ax.plot(strat_daily.index, strat_daily["buy_hold_equity"], label="Buy and hold SPY", lw=1.0)
    ax.set_ylabel("Growth of 1.0")
    ax.set_title("Volatility targeting strategy vs buy and hold SPY")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "chart_strategy.png"), dpi=130)
    plt.close(fig)

    # Chart 3: feature importance
    top = importance.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top.index, top.values)
    ax.set_title("LightGBM feature importance (mean over walk forward folds)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "chart_feature_importance.png"), dpi=130)
    plt.close(fig)

    print(json.dumps(metrics, indent=2))
    print(json.dumps(strat_results, indent=2))


if __name__ == "__main__":
    main()
