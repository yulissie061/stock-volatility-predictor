import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features import (build_features, build_dataset, future_realized_vol,
                      garman_klass_daily, FEATURE_COLUMNS,
                      CROSS_SECTIONAL_COLUMNS, ALL_FEATURE_COLUMNS)
from backtest import rmse, mae, qlike


def make_prices(n=200, seed=7):
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.01, n)
    close = 100 * np.cumprod(1 + rets)
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({
        "Open": close * 0.999, "High": close * 1.005, "Low": close * 0.995,
        "Close": close, "Adj Close": close, "Volume": rng.integers(1_000_000, 5_000_000, n),
    }, index=idx)


def test_features_have_no_lookahead():
    """Changing prices after date t must not change features at or before t."""
    df = make_prices()
    base = build_features(df)
    shocked = df.copy()
    t_pos = 150
    shocked.iloc[t_pos + 1:, shocked.columns.get_loc("Close")] *= 3.0
    shocked.iloc[t_pos + 1:, shocked.columns.get_loc("High")] *= 3.0
    shocked.iloc[t_pos + 1:, shocked.columns.get_loc("Low")] *= 3.0
    shocked.iloc[t_pos + 1:, shocked.columns.get_loc("Volume")] *= 10
    altered = build_features(shocked)
    cols = FEATURE_COLUMNS
    pd.testing.assert_frame_equal(
        base.iloc[:t_pos + 1][cols], altered.iloc[:t_pos + 1][cols],
        check_exact=False, rtol=1e-10, atol=1e-12)


def test_target_is_future_window_only():
    idx = pd.bdate_range("2021-01-01", periods=60)
    rets = pd.Series(np.linspace(-0.02, 0.02, 60), index=idx)
    target = future_realized_vol(rets, horizon=21)
    expected_at_0 = rets.iloc[1:22].std() * np.sqrt(252)
    assert target.iloc[0] == pytest.approx(expected_at_0)
    expected_at_10 = rets.iloc[11:32].std() * np.sqrt(252)
    assert target.iloc[10] == pytest.approx(expected_at_10)
    # Last 21 rows cannot have a full future window.
    assert target.iloc[-21:].isna().all()


def test_target_ignores_past_returns():
    idx = pd.bdate_range("2021-01-01", periods=60)
    rets_a = pd.Series(np.random.default_rng(1).normal(0, 0.01, 60), index=idx)
    rets_b = rets_a.copy()
    rets_b.iloc[:20] = 0.05  # change only the past of row 30
    ta = future_realized_vol(rets_a, horizon=21)
    tb = future_realized_vol(rets_b, horizon=21)
    assert ta.iloc[30] == pytest.approx(tb.iloc[30])


def test_metrics_known_values():
    y = np.array([0.20, 0.30, 0.10])
    p = np.array([0.20, 0.10, 0.10])
    assert rmse(y, p) == pytest.approx(np.sqrt((0.0 ** 2 + 0.2 ** 2 + 0.0) / 3))
    assert mae(y, p) == pytest.approx(0.2 / 3)
    # Perfect forecast: QLIKE equals mean of log(var) + 1.
    perfect = qlike(y, y)
    assert perfect == pytest.approx(np.mean(np.log(y ** 2) + 1.0))
    # QLIKE penalizes a bad forecast more than a good one.
    assert qlike(y, p) > perfect


def test_build_features_columns_and_alignment():
    df = make_prices()
    out = build_features(df)
    for col in FEATURE_COLUMNS + ["target_rv_21", "ret"]:
        assert col in out.columns
    assert len(out) == len(df)
    # First realized vol values need a full trailing window.
    assert np.isnan(out["rv_21"].iloc[10])
    assert not np.isnan(out["rv_21"].iloc[30])


def test_range_and_shape_features_sane():
    df = make_prices()
    out = build_features(df)
    for col in ["garman_klass_21", "ret_skew_21", "ret_kurt_21"]:
        assert col in out.columns
    tail = out.iloc[100:]
    # Garman Klass is an annualized vol estimate: positive and the same
    # order of magnitude as realized vol on this synthetic series.
    assert (tail["garman_klass_21"] > 0).all()
    assert tail["garman_klass_21"].median() == pytest.approx(
        tail["rv_21"].median(), rel=0.6)
    assert np.isfinite(tail["ret_skew_21"]).all()
    assert np.isfinite(tail["ret_kurt_21"]).all()
    gk = garman_klass_daily(df["Open"], df["High"], df["Low"], df["Close"])
    assert (gk >= 0).all()


def test_cross_sectional_features_no_lookahead():
    """Shocking any ticker after date t must not change any ticker's
    features, including the cross sectional ones, at or before t."""
    frames = {"AAA": make_prices(seed=7), "BBB": make_prices(seed=11)}
    base = build_dataset(frames)
    t_pos = 150
    shocked = {k: v.copy() for k, v in frames.items()}
    for col in ["Open", "High", "Low", "Close"]:
        shocked["BBB"].iloc[t_pos + 1:, shocked["BBB"].columns.get_loc(col)] *= 3.0
    shocked["BBB"].iloc[t_pos + 1:, shocked["BBB"].columns.get_loc("Volume")] *= 10
    altered = build_dataset(shocked)
    dates = frames["AAA"].index[:t_pos + 1]
    for ticker in ["AAA", "BBB"]:
        b = base.loc[(base["ticker"] == ticker) & (base.index.isin(dates))]
        a = altered.loc[(altered["ticker"] == ticker)
                        & (altered.index.isin(dates))]
        pd.testing.assert_frame_equal(
            b[ALL_FEATURE_COLUMNS], a[ALL_FEATURE_COLUMNS],
            check_exact=False, rtol=1e-10, atol=1e-12)


def test_cross_sectional_values():
    frames = {"AAA": make_prices(seed=7), "BBB": make_prices(seed=11)}
    ds = build_dataset(frames)
    for col in CROSS_SECTIONAL_COLUMNS:
        assert col in ds.columns
    day = ds.index[100]
    rows = ds.loc[ds.index == day]
    med = rows["rv_21"].median()
    assert rows["cs_median_rv_21"].iloc[0] == pytest.approx(med)
    assert (rows["rv21_rel_cs_median"]
            == rows["rv_21"] / rows["cs_median_rv_21"]).all()


def test_arch_variants_produce_valid_forecasts():
    from models import (garch_forecast_series, egarch_forecast_series,
                        gjr_garch_forecast_series)
    df = make_prices(n=400, seed=3)
    rets = df["Close"].pct_change()
    test_index = df.index[-21:]
    for fn in (garch_forecast_series, egarch_forecast_series,
               gjr_garch_forecast_series):
        preds = fn(rets, test_index)
        assert preds.notna().all()
        assert (preds > 0).all() and (preds < 2.0).all()


from data import validate_frame, validate_cache, DATA_DIR


def test_validate_frame_clean():
    df = make_prices()
    rep = validate_frame(df, ticker="TEST")
    assert rep["ok"] and rep["issues"] == [] and rep["rows"] == len(df)


def test_validate_frame_catches_gaps_and_bad_ohlc():
    df = make_prices()
    calendar = df.index
    broken = df.drop(df.index[50])  # one missing trading day
    broken.iloc[10, broken.columns.get_loc("High")] = broken["Close"].iloc[10] * 0.5
    rep = validate_frame(broken, ticker="TEST", calendar=calendar)
    assert not rep["ok"]
    assert rep["missing_trading_days"] == [str(calendar[50].date())]
    assert any("OHLC" in i for i in rep["issues"])


def test_validate_frame_flags_extreme_move():
    df = make_prices()
    df.iloc[100:, df.columns.get_loc("Close")] *= 0.4  # fake split / bad tick
    rep = validate_frame(df, ticker="TEST")
    assert str(df.index[100].date()) in rep["extreme_moves"]


def test_validate_cache_real_data():
    rep = validate_cache(DATA_DIR)
    for ticker, item in rep["tickers"].items():
        assert item["rows"] > 2900, ticker
        assert "sha256" in item and len(item["sha256"]) == 64
