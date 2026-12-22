import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import TICKERS, download_all
from features import HORIZON
import predict_latest
from predict_latest import AS_OF, build_latest_forecast, training_cutoff


@pytest.fixture(scope="module")
def frames():
    return download_all()


@pytest.fixture(scope="module")
def latest(frames):
    return build_latest_forecast(frames)


def test_training_rows_targets_fully_known(frames, latest):
    """No training row's target window may extend past the as_of close.

    The training set is every pooled row dated on or before each
    ticker's purge cutoff (see predict_latest.build_latest_forecast).
    A row at position p has a target covering trading days p+1..p+21,
    so the check is p + HORIZON <= position of AS_OF for every ticker,
    plus an explicit rebuild of the pooled training rows confirming the
    maximum training date per ticker equals that ticker's cutoff.
    """
    _, meta = latest
    from features import build_features, FEATURE_COLUMNS
    for ticker in TICKERS:
        idx = frames[ticker].index
        asof_pos = idx.get_loc(AS_OF)
        cutoff = training_cutoff(idx)
        cutoff_pos = idx.get_loc(cutoff)
        assert cutoff_pos + HORIZON <= asof_pos, ticker
        assert meta["training"]["cutoff_by_ticker"][ticker] == str(cutoff.date())
        # Rebuild this ticker's training rows exactly as the module does
        # and confirm none of them is dated after the cutoff.
        f = build_features(frames[ticker])
        rows = f.loc[f.index <= cutoff].dropna(
            subset=FEATURE_COLUMNS + ["target_rv_21"])
        assert len(rows) > 500, ticker
        assert rows.index.max() == cutoff, ticker
        # The target of the last training row uses returns only up to
        # AS_OF: its window ends at position cutoff_pos + HORIZON.
        assert idx[cutoff_pos + HORIZON] == AS_OF, ticker


def test_forecast_table_one_row_per_ticker_no_nans(latest):
    table, meta = latest
    assert len(table) == len(TICKERS)
    assert set(table["ticker"]) == set(TICKERS)
    assert (table["as_of"] == str(AS_OF.date())).all()
    numeric = ["last_close", "daily_return_pct", "trailing_rv_21_pct",
               "lightgbm_forecast_vol_pct", "garch_forecast_vol_pct",
               "diff_vs_trailing_pp"]
    assert not table[numeric].isna().any().any()
    assert (table["lightgbm_forecast_vol_pct"] > 0).all()
    assert (table["garch_forecast_vol_pct"] > 0).all()
    assert set(table["vol_direction"]) <= {"up", "down", "flat"}
    # Difference column is LightGBM forecast minus trailing, in points.
    diff = (table["lightgbm_forecast_vol_pct"]
            - table["trailing_rv_21_pct"])
    pd.testing.assert_series_equal(
        table["diff_vs_trailing_pp"], diff.round(4),
        check_names=False)
    # SPY strategy position follows the vol target rule and its cap.
    spy = table.loc[table["ticker"] == "SPY"].iloc[0]
    expected = float(np.clip(
        0.15 / (spy["lightgbm_forecast_vol_pct"] / 100.0), 0.0, 1.5))
    assert spy["spy_strategy_position"] == pytest.approx(expected, abs=1e-3)
    others = table.loc[table["ticker"] != "SPY", "spy_strategy_position"]
    assert others.isna().all()
