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

## 2026-12-22, latest forecast capability (predict_latest.py)
- New permanent script predict_latest.py: trains the pooled LightGBM
  only on rows whose target is fully known (per ticker cutoff
  2026-11-19, 21 trading days before the as of date, 29,260 pooled
  training rows), then forecasts next 21 trading day annualized
  realized vol from the latest feature row, with a GARCH(1,1) forecast
  fit on returns up to and including the as of close alongside.
- First run, as of 2026-12-21 close (cached data already ended
  2026-12-21 for all 10 tickers, no refresh needed; no intraday
  2026-12-22 data used). Horizon: 2026-12-22 to approximately
  2027-01-19. Output in results/latest_forecast.json and .csv.
- Context: the trailing 21 days were unusually volatile in this data
  (a large market move on 2026-11-23; NVDA moved 31.5 percent that
  day), so trailing vol is elevated and both models mostly forecast
  vol to fall back. SPY: trailing 29.23 percent, LightGBM 22.06,
  GARCH 19.59, implied vol target position 0.68. QQQ: trailing 43.20,
  LightGBM 24.74, GARCH 28.70. NVDA: trailing 140.49, LightGBM 43.10,
  GARCH 65.95. TSLA: trailing 72.93, LightGBM 36.51, GARCH 57.77.
  Only AAPL (plus 2.28 points) and AMZN (plus 3.02) are forecast up;
  JPM is flat (plus 0.01).
- These are volatility magnitude forecasts, not price direction
  predictions. Tests: 11 passed (2 new: training purge check and
  forecast table completeness).

## Backlog (in order)
1. DONE Data pipeline robustness (missing days, corporate actions, cache checksums).
2. DONE Feature expansion: Parkinson and Garman Klass volatility, skewness and kurtosis, cross sectional features.
3. DONE GARCH variants: EGARCH, GJR-GARCH comparison.
4. DONE LightGBM walk forward hyperparameter tuning.
5. DONE Feature ablation and selection (2026-12-23, entry below).
6. DONE Strategy improvements: turnover constraint, transaction cost sensitivity (2026-12-24).
7. DONE Risk metrics: max drawdown detail, VaR, rolling Sharpe (2026-12-25).
8. DONE Error breakdown by ticker and by volatility regime (2026-12-26, entry below).
9. README and interview talk track polish.

## 2026-12-22, backlog 4 tuning grid PRE-DECLARED (written before any tuning run)
- Grid (24 combinations, everything else fixed at the current defaults:
  n_estimators 400, subsample 0.9, random_state 42):
  num_leaves in {15, 31, 63}; learning_rate in {0.03, 0.05};
  min_child_samples in {20, 40}; colsample_bytree in {0.8, 1.0}.
- Selection rule: inside each walk forward fold, the grid is scored only
  on SPY rows in the last 365 calendar days of that fold's training
  window (with the usual 21 trading day purge before the validation
  block), by validation RMSE. The winning combination for that fold is
  then retrained on the fold's full training window and used for that
  fold's test year. Test data is never used for selection.
- The tuned walk forward result will be reported next to the default
  parameter result either way, improved or not.

## 2026-12-22, backlog 2: feature expansion
- Added per ticker: garman_klass_21 (Garman Klass range estimator,
  floored at zero, 21 day mean, annualized), ret_skew_21 and
  ret_kurt_21 (rolling 21 day return skewness and excess kurtosis).
  parkinson_21 already existed since v1 and stays. Added cross
  sectional features in build_dataset: cs_median_rv_21 (pooled median
  rv_21 that date), rv21_rel_cs_median, rv21_minus_cs_median. All use
  data up to and including date t only; the existing contamination
  test now covers the new per ticker features and a new dataset level
  contamination test covers the cross sectional ones. Tests: 14
  passed (3 new).
- Result, honestly: the expanded feature set made the walk forward
  test metrics WORSE. Test period 2020-01-02 to 2026-11-19, n = 1,731,
  SPY. LightGBM before: RMSE 0.1079, MAE 0.0631, QLIKE -2.214. After:
  RMSE 0.1123, MAE 0.0668, QLIKE -1.957. GARCH(1,1) unchanged at
  0.1081 / 0.0657 / -2.168, so LightGBM now trails GARCH on all three
  metrics. The new features are heavily used (cs_median_rv_21 is the
  second most important feature, skew and kurtosis also rank high),
  which reads as overfitting to the pooled cross section rather than
  signal for SPY itself. Strategy on the new forecasts: annualized
  return 9.72 percent (was 9.37), Sharpe 0.64 (was 0.65), max
  drawdown -23.4 percent (was -19.8). The features stay in the code
  and in the comparison record; items 3 and 4 below are measured on
  this expanded set, and any later feature selection work can use
  this entry as the before picture.

## 2026-12-22, backlog 3: GARCH variants
- Added EGARCH(1,1,1) and GJR-GARCH(1,1,1) through a shared
  arch_forecast_series with exactly the same walk forward basis as
  GARCH(1,1): same test dates, same 21 day refit blocks, same trailing
  1000 day window ending the day before each block, same percent
  scaling. One implementation note: the arch package offers no
  analytic multi step forecast for EGARCH, so EGARCH uses its
  simulation forecast (1000 simulations, fixed seed 42) while the
  other two use the analytic forecast. Failed fits would be left NaN;
  in this run no block failed and all models score on the same
  n = 1,731 days, test period 2020-01-02 to 2026-11-19, SPY.
- Results (RMSE / MAE / QLIKE): EGARCH 0.1070 / 0.0660 / -2.246;
  GJR-GARCH 0.1114 / 0.0698 / -2.292; GARCH(1,1) 0.1081 / 0.0657 /
  -2.168; LightGBM with the expanded feature set 0.1123 / 0.0668 /
  -1.957. So EGARCH has the best RMSE, GJR-GARCH the best QLIKE,
  GARCH(1,1) the best MAE, and the expanded LightGBM currently trails
  all three ARCH variants on RMSE and QLIKE. Tests: 15 passed
  (1 new smoke test covering all three ARCH variants).

## 2026-12-22, backlog 4: walk forward LightGBM tuning
- Ran exactly the pre-declared grid (24 combinations) and selection
  rule from the pre-declaration above: per fold, grid scored on SPY
  rows in the last 365 days of the training window with a 21 trading
  day purge, winner retrained on the full training window. Selection
  never touched test data. Implementation in tuning.py, integrated
  into run_backtest as lightgbm_tuned.
- Chosen parameters by test year (num_leaves / learning_rate /
  min_child_samples / colsample_bytree): 2020: 15 / 0.03 / 20 / 1.0;
  2021: 31 / 0.03 / 40 / 0.8; 2022: 15 / 0.03 / 20 / 0.8; 2023: 15 /
  0.03 / 20 / 0.8; 2024: 15 / 0.03 / 20 / 0.8; 2025: 63 / 0.03 / 20 /
  1.0; 2026: 15 / 0.03 / 40 / 0.8. Learning rate 0.03 won every fold;
  the modal winner is 15 / 0.03 / 20 / 0.8.
- Test result (same period 2020-01-02 to 2026-11-19, n = 1,731, SPY):
  tuned RMSE 0.1118, MAE 0.0649, QLIKE -2.141 versus default
  parameters on the same expanded features 0.1123 / 0.0668 / -1.957.
  Tuning improved all three metrics modestly, MAE by the most, and
  the tuned MAE is the best of any model in the current comparison.
  But the tuned LightGBM still trails EGARCH (RMSE 0.1066, QLIKE
  -2.253) and GARCH(1,1) (RMSE 0.1081, QLIKE -2.168) on RMSE and
  QLIKE. Note: EGARCH figures moved slightly between the item 3 run
  (0.1070 / -2.246) and this run (0.1066 / -2.253); its forecast is
  simulation based and shows small run to run Monte Carlo variation
  despite the fixed seed.
- predict_latest.py now trains its final model with the modal tuned
  parameters (recorded in the output meta as model_params) and was
  rerun. New latest forecast, as of 2026-12-21 close, next 21 trading
  days: SPY LightGBM 17.39 percent (was 22.06 in the v1 based run),
  trailing rv_21 29.23, GARCH 19.59, implied vol target position
  0.86 (was 0.68). All 10 tickers now forecast vol down versus their
  trailing readings, which are still elevated by the late November
  shock in this data. Full table in results/latest_forecast.json.
- Tests: 15 passed. Strategy (driven by the default parameter
  LightGBM in run_strategy) unchanged in this run: annualized return
  9.72 percent, Sharpe 0.64, max drawdown -23.4 percent.

## 2026-12-23, backlog 5: feature ablation and selection
- Method: ablation.py runs 8 configurations on exactly the same walk
  forward basis as the main backtest (expanding window, per test year
  retrain, 21 trading day purge, default LightGBM parameters, SPY,
  test period 2020-01-02 to 2026-11-19, n = 1,731 for every config).
  Groups: cross_sectional (cs_median_rv_21, rv21_rel_cs_median,
  rv21_minus_cs_median), skew_kurt (ret_skew_21, ret_kurt_21),
  garman_klass (garman_klass_21). Full table in results/ablation.json.
- Results (RMSE / MAE / QLIKE):
  v1 0.1079 / 0.0631 / -2.214;
  full expanded 0.1123 / 0.0668 / -1.957;
  full minus cross_sectional 0.1120 / 0.0655 / -2.111;
  full minus skew_kurt 0.1124 / 0.0672 / -2.080;
  full minus garman_klass 0.1139 / 0.0688 / -1.997;
  v1 plus cross_sectional 0.1139 / 0.0694 / -2.138;
  v1 plus skew_kurt 0.1109 / 0.0658 / -2.130;
  v1 plus garman_klass 0.1090 / 0.0628 / -2.209.
  The v1 and full rows reproduce the backlog 2 before and after
  figures exactly, which validates the ablation harness.
- Reading, honestly: every added group hurts RMSE on its own (cross
  sectional worst, plus 0.0060; skew and kurtosis plus 0.0030;
  Garman Klass plus 0.0011, though Garman Klass alone slightly
  improves MAE). Removing any single group from the full set does
  not recover v1 either, so the damage is not one bad group, it is
  the groups interacting. No configuration beats v1 on RMSE.
- Decision applied: DEFAULT_FEATURE_COLUMNS in features.py is now
  the v1 column set, and models, backtest, tuning, and
  predict_latest all use it by default. The expanded columns are
  still computed and stay available as ALL_FEATURE_COLUMNS for
  explicit comparison runs; nothing was deleted.
- Full backtest rerun on the v1 default (report.py): LightGBM
  0.1079 / 0.0631 / -2.214, exactly the v1 baseline; strategy back
  to annualized return 9.37 percent, Sharpe 0.65, max drawdown
  -19.8 percent (expanded set had 9.72 percent, 0.64, -23.4).
  Tuned LightGBM rerun on the v1 set: RMSE 0.1086, MAE 0.0634,
  QLIKE -2.232, so tuning on v1 does not beat the default parameters
  on RMSE (it does post the best QLIKE of the LightGBM variants).
  EGARCH remains the best RMSE overall at 0.1065 in this rerun.
- predict_latest.py rerun with the new modal tuned parameters
  (15 / 0.03 / 20 / 1.0, the 2023 and 2024 fold winner on the v1
  set). Latest forecast, as of 2026-12-21 close: SPY LightGBM
  21.99 percent (was 17.39 on the expanded set), trailing rv_21
  29.23, GARCH 19.59, implied vol target position 0.68 (was 0.86).
  Data note: on 2026-12-23, yfinance returned no completed
  2026-12-22 bar (the only extra row was the intraday 2026-12-23
  bar, which was not used), so 2026-12-21 remains the latest
  completed close in the cache; cache revalidated clean, 3,010
  rows per ticker, validation ok.
- Tests: 19 passed (4 new ablation tests).

## 2026-12-24, backlog 6 grid PRE-DECLARED (written before the sensitivity run)
- Variants: baseline (no constraint), daily turnover cap 0.25,
  rebalance band 0.10, cap 0.25 plus band 0.10. Costs per unit
  turnover: 0, 1, 5, 10, 25 basis points. Same saved walk forward
  LightGBM forecasts as the baseline strategy, no model retraining.
- Every cell will be reported either way, improved or not, next to
  the baseline at the original 5 basis point cost.

## 2026-12-24, backlog 6: strategy improvements, turnover and costs
- strategy.py now takes optional cost_per_turnover, max_daily_turnover
  (cap on the absolute position change per day) and rebalance_band
  (trade only when the desired position differs from the current one
  by at least the band). Defaults are the original baseline, verified
  exactly: rerunning the baseline on the saved forecasts reproduces
  results/strategy.json to the last digit (annualized return
  0.09374857376469943, Sharpe 0.6534669719244421, drawdown
  -0.19787898497969925). New turnover bookkeeping is reported in every
  run: total and mean daily turnover, rebalance days, max daily
  turnover observed.
- Sensitivity grid (strategy_analysis.py, pre-declared above, same
  saved walk forward forecasts, test period 2020-01-03 to 2026-11-19,
  n = 1,730 days; full table in results/strategy_sensitivity.json):
  baseline total turnover 144.14 over 1,712 rebalance days, mean
  position 0.926. Cost sensitivity of the baseline (annualized
  return / Sharpe): 0 bps 10.42 percent / 0.73; 1 bp 10.21 / 0.71;
  5 bps 9.37 / 0.65; 10 bps 8.33 / 0.58; 25 bps 5.18 / 0.36.
  Costs are a first order drag on this strategy, as reported.
- Cap 0.25 alone: total turnover 137.03, and slightly better at every
  cost (5 bps: 9.79 percent / 0.68; 25 bps: 5.80 / 0.40). The cap
  binds rarely, so the turnover saving is small; the gain comes from
  smoothing the largest one day position jumps.
- Band 0.10 alone: rebalance days fall to 565, total turnover to
  103.56 (down 28 percent), and it also improves every cost cell
  (5 bps: 9.69 percent / 0.67; 25 bps: 6.67 / 0.46).
- Cap plus band: total turnover 95.97 (down 33 percent), 569
  rebalance days, best at every cost level (5 bps: 10.14 percent /
  Sharpe 0.71; 0 bps: 10.84 / 0.76; 25 bps: 7.34 / 0.51). Honest
  caveat: its maximum drawdown is -19.96 percent at 5 bps, slightly
  deeper than the baseline -19.79 percent, and these are in sample
  execution variants on one test period, not a new forecast edge.
- Decision: the baseline stays the headline default in
  run_strategy and results/strategy.json for comparability; the
  constrained variants are opt in parameters, with cap plus band
  the recommended execution setting when this is presented.
- Tests: 24 passed (5 new in tests/test_strategy.py: baseline
  equivalence, cap respected, band reduces trading and every move
  clears the band, higher cost never helps, invalid constraints
  rejected).
- Latest forecast rerun after a data refresh: yfinance on
  2026-12-24 returned the completed 2026-12-22 and 2026-12-23 bars
  plus an intraday 2026-12-24 bar, which was trimmed and not used.
  Cache now ends at the 2026-12-23 close, 3,012 rows per ticker,
  validation ok. predict_latest AS_OF moved to 2026-12-23. SPY:
  LightGBM 18.71 percent (was 21.99 as of 2026-12-21), trailing
  rv_21 20.48 (was 29.23, the late November shock is rolling out of
  the 21 day window), GARCH 17.77, implied vol target position 0.80
  (was 0.68). Full table in results/latest_forecast.json.
- Backlog 6 DONE. Next: 7, risk metrics (VaR, rolling Sharpe).

## 2026-12-25, backlog 7: risk metrics (VaR, CVaR, rolling Sharpe, drawdown detail)
- New risk.py plus risk_analysis.py: computed on the saved baseline
  strategy run (results/strategy_daily.csv, 5 bps cost, test period
  2020-01-03 to 2026-11-19, n = 1,730 days), no model retraining and
  no change to results/strategy.json. Full table in
  results/risk_metrics.json.
- Historical VaR uses the empirical quantile with the lower method
  (an actually observed day, no interpolation). Strategy daily VaR
  95 percent -1.47 percent, CVaR 95 -2.19; VaR 99 -2.60, CVaR 99
  -3.45. Parametric (normal) VaR 99 is -2.07, well inside the
  historical -2.60, so the strategy return tail is fatter than
  normal at the 99 level, as expected. Buy and hold is worse on
  every tail figure (VaR 95 -1.77, CVaR 95 -3.01, VaR 99 -3.55,
  CVaR 99 -5.38).
- Rolling 252 day Sharpe, strategy: last 0.44, mean 0.92, min -1.10,
  max 2.83, positive in 82.5 percent of the 1,479 windows. Buy and
  hold: last 0.65, mean 1.08, positive in 83.4 percent. Honest read:
  the vol targeting strategy Sharpe is lower and less often
  positive than buy and hold on rolling windows too; its edge in
  this rebuild remains drawdown and tail control, not Sharpe.
- Drawdown detail, strategy: worst drawdown -19.79 percent (matches
  strategy.json), peak 2021-11-18, trough 2022-10-12, recovered
  2023-12-13, 225 trading days down, 294 to recover, 519 under
  water. Buy and hold worst: -34.10 percent, peak 2020-02-19,
  trough 2020-03-23 (the COVID crash), recovered 2020-08-18, 126
  days under water.
- Tests: 31 passed (7 new in tests/test_risk.py: known series VaR,
  CVaR at or below VaR, parametric close to historical on normal
  data, rolling Sharpe on a positive series, drawdown detail with
  and without recovery, report shape).
- Latest forecast rerun: cache refreshed to the 2026-12-24 close
  (2026-12-25 is a market holiday), 3,013 rows per ticker,
  validation ok. SPY LightGBM 18.01 percent (was 18.71 as of
  2026-12-23), trailing 20.51, GARCH 17.17, implied vol target
  position 0.83 (was 0.80).
- Backlog 7 DONE. Next: 8, error breakdown by ticker and by
  volatility regime.

## 2026-12-26, backlog 8 PRE-DECLARED (written before the breakdown run)
- Same walk forward basis as the main backtest: expanding window,
  retrain once per test year on the pooled universe, 21 trading day
  purge, default LightGBM parameters, v1 feature set, test period
  2020-01-01 to the last date with a fully observed target. One pooled
  model per test year predicts every ticker that year (the SPY run
  trains exactly the same models; its SPY rows must reproduce the
  saved metrics.json LightGBM figures, which is the harness check).
- Models scored per ticker: LightGBM and GARCH(1,1) (same
  arch_forecast_series basis as the SPY benchmark, fit per ticker on
  that ticker's own returns). EGARCH and GJR are SPY only in this
  project and are not in the per ticker breakdown.
- Per group: RMSE, MAE, QLIKE, bias (mean forecast minus realized),
  mean realized vol, and n.
- Regimes are descriptive groupings only, never model inputs: by
  trailing rv_21 at the forecast date (information available at t),
  split at the pooled test sample terciles of trailing rv_21 into
  low, mid, and high. Thresholds are computed from the test sample
  itself and are reported in the output; the grouping is a summary
  of where errors fall, not an out of sample rule.
- Every ticker and every regime will be reported either way.

## 2026-12-26, backlog 8: error breakdown by ticker and by regime
- New errors.py plus error_analysis.py, on the pre-declared basis
  above. Pooled rows: 17,340 (1,734 per ticker, test period
  2020-01-02 to 2026-11-24; the headline SPY period ends 2026-11-19
  because the aligned headline frame drops 3 dates where another
  model is NaN). Harness check passed: on the saved aligned SPY
  dates, LightGBM reproduces metrics.json exactly (n = 1,731,
  RMSE 0.1079). Full tables in results/error_breakdown.json and
  results/error_forecasts.csv.
- Overall pooled: LightGBM RMSE 0.1584, MAE 0.1008, QLIKE -1.047,
  bias -0.0108. GARCH RMSE 0.1722, MAE 0.1149, QLIKE -1.035,
  bias +0.0195. LightGBM wins pooled RMSE and MAE, GARCH wins
  pooled QLIKE narrowly, and GARCH overforecasts on average while
  LightGBM underforecasts.
- By ticker (LightGBM RMSE / GARCH RMSE): QQQ 0.1105 / 0.1150;
  SPY 0.1083 / 0.1081 (a tie in practice, and on the aligned SPY
  dates LightGBM is 0.1079); MSFT 0.1186 / 0.1397; GOOGL 0.1194 /
  0.1274; AMZN 0.1218 / 0.1468; AAPL 0.1301 / 0.1317; JPM 0.1459 /
  0.1598; META 0.1805 / 0.2590; NVDA 0.2138 / 0.2167; TSLA 0.2597 /
  0.2393. LightGBM has the lower RMSE on 9 of 10 tickers; TSLA is
  the exception, and it is also the largest absolute error and the
  largest underforecast bias (bias -0.0715, mean realized 0.6019).
  NVDA bias -0.0453 and META -0.0309 are the next largest
  underforecasts. The error ranking tracks the realized vol ranking
  (TSLA, NVDA, META are the highest vol names), so much of the
  per ticker gap is vol level, not a ticker specific failure.
- By regime (trailing rv_21 terciles of the pooled test sample:
  low at or below 0.2253, high above 0.3566; n = 5,780 each):
  low LightGBM RMSE 0.0999 vs GARCH 0.1025; mid 0.1484 vs 0.1593;
  high 0.2081 vs 0.2304. LightGBM wins RMSE and MAE in all three
  regimes; QLIKE is split (GARCH better in low, LightGBM better in
  mid and high). Errors scale with the vol level for both models.
  In the high regime LightGBM underforecasts (bias -0.0216) while
  GARCH overforecasts (+0.0324); in low, both overforecast slightly.
- Two small group cautions, reported rather than smoothed over:
  SPY high regime has only n = 62 days (SPY trailing vol rarely
  sits in the pooled top tercile); there LightGBM RMSE 0.2513 is
  worse than GARCH 0.2278 with a large +0.1657 overforecast bias,
  on a small and unusual sample. TSLA low regime has n = 2 and is
  not interpretable.
- Tests: 36 passed (5 new in tests/test_errors.py).
- Latest forecast rerun: 2026-12-25 was a market holiday, so the
  latest completed close is still 2026-12-24; the forecast is
  unchanged, SPY LightGBM 18.01 percent, trailing 20.51, GARCH
  17.17, implied vol target position 0.83.
- Backlog 8 DONE. Next and last: 9, README and interview talk track.
