# Stock Volatility Predictor

A research reproduction of a quantitative analysis project: predicting the next 21 trading days of realized volatility for US listed stocks and ETFs with a LightGBM model, benchmarking it against a traditional GARCH(1,1), and using the forecast to run a volatility targeting strategy on SPY.

This repository was rebuilt from the project description on Linglong Luo's resume (Quantitative Analysis Project, December 2024 to April 2025). The original code was not preserved, so this is a faithful reimplementation of the described method, run end to end on current public data. All numbers below are the actual output of the code in this repository.

## Method

1. Data. Daily OHLCV from Yahoo Finance via yfinance, US listings only, USD, US trading calendar. Primary instrument SPY, plus QQQ, AAPL, MSFT, NVDA, AMZN, META, GOOGL, TSLA, JPM. Downloaded 2026-12-22, covering 2015-01-02 to 2026-12-21 (3,010 trading days per ticker). CSVs are cached under `data/` and the exact download date and per ticker range are recorded in `results/data_info.json`.
2. Features. Per ticker, from returns only, using data up to and including day t: lagged realized volatility over 5, 10, 21, and 63 days, rolling return mean and standard deviation, mean squared and mean absolute returns over 21 days, Parkinson range based volatility over 21 days, mean log high low range, volume change and volume ratio, and day of week. The target is the realized volatility of daily returns over t+1 to t+21, annualized.
3. LightGBM. A pooled gradient boosting regressor trained on all ten tickers, retrained once per test year on an expanding window. Training rows whose 21 day target window would overlap the test year are purged at the boundary, so no test information enters training.
4. GARCH benchmark. A GARCH(1,1) fit on SPY daily returns (in percent), refit every 21 trading days on the trailing 1,000 days. The 21 daily variance forecasts are averaged, converted to decimal variance, annualized with a factor of 252, and square rooted, which makes the GARCH number directly comparable to the target.
5. Evaluation. Walk forward over the test period 2020-01-02 to 2026-11-19 (the target needs 21 future trading days, so scoring ends about one month before the last price date). Metrics: RMSE, MAE, and QLIKE on annualized volatility, computed on identical SPY dates for both models (n = 1,731).
6. Strategy. Volatility targeting on SPY. At each close, the next day position is 15 percent target volatility divided by the LightGBM forecast, clipped to leverage between 0 and 1.5. Transaction costs are 5 basis points per unit of turnover. The risk free rate is assumed to be zero. Returns use unadjusted SPY Close prices, and buy and hold is scored on the same series over the same days, so the comparison is like for like.

## Results

Forecast accuracy, SPY, test period 2020-01-02 to 2026-11-19:

| Model | RMSE | MAE | QLIKE |
| --- | --- | --- | --- |
| LightGBM | 0.1079 | 0.0631 | -2.214 |
| GARCH(1,1) | 0.1081 | 0.0657 | -2.168 |

LightGBM is slightly better than GARCH on all three metrics in this reproduction, by a small margin.

Feature ablation note (2026-12-23): an expanded feature set (Garman Klass volatility, return skewness and kurtosis, and cross sectional median features) was tested group by group on the same walk forward basis in `ablation.py`, with full results in `results/ablation.json`. Every added group made RMSE worse on its own, and no leave one group out version of the full set recovered the baseline, so the default model keeps the feature set listed in step 2 above. The expanded columns are still computed and remain available for explicit comparison runs. EGARCH, tested separately, scores RMSE 0.1065 on the same dates, slightly better than LightGBM; see `results/metrics.json` for the full comparison.

Strategy, 2020-01-03 to 2026-11-19 (1,730 trading days, mean position 0.93):

| Series | Annualized return | Annualized vol | Sharpe | Max drawdown | Total return |
| --- | --- | --- | --- | --- | --- |
| Vol targeting strategy | 9.37% | 14.35% | 0.65 | -19.8% | +77.3% |
| Buy and hold SPY | 13.53% | 20.08% | 0.67 | -34.1% | +120.4% |

The strategy does what volatility targeting is supposed to do: it cuts realized volatility from 20.1 percent to 14.4 percent and nearly halves the maximum drawdown, at the cost of lower total return. Its Sharpe ratio is about the same as buy and hold over this test period.

### About the resume figures

The resume reports 17.8 percent annualized returns and a Sharpe ratio of 1.52 for the original project. Those figures came from the original December 2024 to April 2025 project, with its own data window, universe, and strategy settings, which were not preserved. This reproduction, over a much longer and harder test period (2020 to 2026, including the 2020 crash, the 2022 bear market, and the 2025 volatility episodes), produces 9.37 percent annualized return and a Sharpe ratio of 0.65. The two sets of numbers are not directly comparable, and no attempt was made to tune the period, universe, or parameters to match the resume figures.

## Files

| File | What it does |
| --- | --- |
| `data.py` | Downloads and caches daily OHLCV for the ten US tickers, records download metadata. |
| `features.py` | Builds no lookahead features and the next 21 day realized volatility target. |
| `models.py` | LightGBM training and the walk forward GARCH(1,1) forecast series. |
| `backtest.py` | Expanding window walk forward evaluation with purged boundaries, RMSE, MAE, QLIKE. |
| `strategy.py` | Volatility targeting strategy on SPY and performance metrics. |
| `report.py` | Runs the whole pipeline and writes JSON results and charts into `results/`. |
| `ablation.py` | Group by group feature ablation on the same walk forward basis, writes `results/ablation.json`. |
| `tests/test_project.py` | Pytest tests: feature no lookahead, target construction, metric functions. |
| `results/` | `metrics.json`, `strategy.json`, `data_info.json`, forecast and strategy CSVs, feature importance CSV, and three charts (forecasts, strategy equity, feature importance). |

## How to run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python report.py
.venv/bin/python -m pytest tests/ -q
```

## Disclaimer

This is a research reproduction for educational purposes. It is not investment advice, and past performance in a backtest does not predict future results.
