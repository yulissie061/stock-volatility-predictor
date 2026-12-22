# Optimization log

Rebuild of the resume Quantitative Analysis Project (LightGBM volatility
forecast vs GARCH, SPY volatility targeting). US data only via yfinance:
SPY primary, universe QQQ, AAPL, MSFT, NVDA, AMZN, META, GOOGL, TSLA, JPM,
2015-01-01 to latest trading day, USD. All figures are measured output of
this code. The resume figures (17.8 percent annualized return, Sharpe 1.52)
belong to the original project window and universe and are never targeted.

## Baseline v1 (2026-12-22)
- Test period 2020-01-02 to 2026-11-19, n = 1,731 forecast days.
- LightGBM RMSE 0.1079, MAE 0.0631, QLIKE -2.214. GARCH(1,1) RMSE 0.1081,
  MAE 0.0657, QLIKE -2.168.
- Vol targeting strategy: annualized return 9.37 percent, vol 14.35
  percent, Sharpe 0.65, max drawdown -19.8 percent. Buy and hold SPY:
  13.53 percent, Sharpe 0.67, max drawdown -34.1 percent.
- Tests: 5 passed.

## 2026-12-22, backlog 1: data pipeline robustness
- Added data.validate_frame and data.validate_cache: required columns,
  NaN prices, duplicate or unsorted dates, OHLC ordering, positive prices,
  non negative volume, trading days missing against the SPY reference
  calendar, extreme single day moves above 35 percent log return flagged
  for corporate action review, and SHA256 checksums per cached CSV written
  to data/validation.json.
- Real cache result: all 10 tickers pass, 3,010 rows each, no missing
  trading days, no extreme moves flagged.
- Tests: 9 passed (4 new). Full backtest rerun: strategy.json identical,
  metrics.json identical except LightGBM RMSE last digit float noise
  (0.10794065624986737 to 0.10794065624986736). No performance change, as
  expected for a validation only change.

## Backlog (in order)
1. DONE Data pipeline robustness (missing days, corporate actions, cache checksums).
2. Feature expansion: Parkinson and Garman Klass volatility, skewness and kurtosis, cross sectional features.
3. GARCH variants: EGARCH, GJR-GARCH comparison.
4. LightGBM walk forward hyperparameter tuning.
5. Strategy improvements: turnover constraint, transaction cost sensitivity.
6. Risk metrics: max drawdown detail, VaR, rolling Sharpe.
7. Error breakdown by ticker and by volatility regime.
8. README and interview talk track polish.
