import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from strategy import apply_turnover_constraints, run_strategy


def make_inputs(n=120, seed=5):
    idx = pd.bdate_range("2022-01-03", periods=n)
    rng = np.random.default_rng(seed)
    rets = pd.Series(rng.normal(0.0005, 0.01, n), index=idx)
    fc = pd.Series(np.linspace(0.10, 0.30, n), index=idx)
    return rets, fc


def test_baseline_matches_unconstrained_rule():
    rets, fc = make_inputs()
    out, res = run_strategy(rets, fc)
    desired = (0.15 / fc).clip(0, 1.5).shift(1)
    pd.testing.assert_series_equal(
        out["position"], desired.dropna(), check_names=False)
    assert res["cost_per_unit_turnover"] == 0.0005
    assert res["max_daily_turnover"] is None


def test_turnover_cap_is_respected():
    rets, fc = make_inputs()
    out, res = run_strategy(rets, fc, max_daily_turnover=0.25)
    assert out["turnover"].max() <= 0.25 + 1e-12
    assert res["max_daily_turnover_observed"] <= 0.25 + 1e-12
    base_out, base_res = run_strategy(rets, fc)
    assert res["total_turnover"] <= base_res["total_turnover"] + 1e-9


def test_rebalance_band_reduces_trading():
    rets, fc = make_inputs()
    _, base = run_strategy(rets, fc)
    out, res = run_strategy(rets, fc, rebalance_band=0.10)
    assert res["n_rebalance_days"] < base["n_rebalance_days"]
    assert res["total_turnover"] < base["total_turnover"]
    # Every executed move is at least the band, except a capped or
    # first move; here uncapped, so all moves clear the band.
    moves = out.loc[out["turnover"] > 1e-12, "turnover"]
    assert (moves >= 0.10 - 1e-12).all()


def test_higher_cost_never_helps():
    rets, fc = make_inputs()
    _, free = run_strategy(rets, fc, cost_per_turnover=0.0)
    _, pricey = run_strategy(rets, fc, cost_per_turnover=0.0025)
    assert pricey["strategy"]["total_return"] < free["strategy"]["total_return"]
    assert pricey["strategy"]["annualized_return"] < free["strategy"]["annualized_return"]


def test_invalid_constraints_rejected():
    desired = pd.Series([0.5, 0.6], index=pd.bdate_range("2022-01-03", periods=2))
    with pytest.raises(ValueError):
        apply_turnover_constraints(desired, max_daily_turnover=0)
    with pytest.raises(ValueError):
        apply_turnover_constraints(desired, rebalance_band=-0.1)
