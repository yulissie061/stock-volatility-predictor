"""Run the backlog 8 error breakdown and write the result files.

Writes results/error_breakdown.json and results/error_forecasts.csv.
The SPY LightGBM rows are checked against the saved headline metrics
in results/metrics.json before anything is written: the pooled per
year models are the same ones the SPY backtest trains, so the SPY
LightGBM RMSE must match to float tolerance.
"""
import json
import os

import pandas as pd

from backtest import score
from data import download_all
from errors import add_garch, error_breakdown, walk_forward_all_tickers
from features import build_dataset, daily_returns

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
TEST_START = "2020-01-01"


def main():
    frames = download_all()
    dataset = build_dataset(frames)
    frame = walk_forward_all_tickers(dataset, TEST_START)
    returns = {t: daily_returns(f["Close"]) for t, f in frames.items()}
    frame = add_garch(frame, returns)

    # Harness check: SPY LightGBM rows reproduce the headline metrics.
    with open(os.path.join(RESULTS, "metrics.json")) as f:
        headline = json.load(f)["lightgbm"]
    # The headline metrics are scored on the aligned frame in
    # results/spy_forecasts.csv (all models present), which drops a
    # few dates where another model is NaN; compare on those dates.
    saved = pd.read_csv(os.path.join(RESULTS, "spy_forecasts.csv"),
                        index_col=0, parse_dates=True)
    spy_all = frame.loc[frame["ticker"] == "SPY"]
    spy = spy_all.loc[spy_all.index.isin(saved.index)] \
        .dropna(subset=["lightgbm"])
    spy_score = score(spy["realized"], spy["lightgbm"])
    assert spy_score["n"] == headline["n"], (spy_score["n"], headline["n"])
    assert abs(spy_score["rmse"] - headline["rmse"]) < 1e-9, spy_score
    print(f"harness check ok: SPY LightGBM n={spy_score['n']} "
          f"RMSE={spy_score['rmse']:.6f} matches metrics.json")

    breakdown, frame = error_breakdown(frame)
    breakdown["harness_check"] = {
        "spy_lightgbm_n": spy_score["n"],
        "spy_lightgbm_rmse": spy_score["rmse"],
        "matches_metrics_json": True,
    }
    with open(os.path.join(RESULTS, "error_breakdown.json"), "w") as f:
        json.dump(breakdown, f, indent=2)
    frame.to_csv(os.path.join(RESULTS, "error_forecasts.csv"))
    print(json.dumps({k: breakdown[k] for k in
                      ("test_start", "test_end", "n_rows",
                       "regime_thresholds", "overall")}, indent=2))
    return breakdown


if __name__ == "__main__":
    main()
