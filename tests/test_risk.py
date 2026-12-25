import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from risk import (drawdown_detail, historical_var_cvar, parametric_var,
                  risk_report, rolling_sharpe)


def test_var_cvar_on_known_series():
    # 100 days: 95 days at +0.001, 5 days at -0.02.
    r = pd.Series([0.001] * 95 + [-0.02] * 5)
    out = historical_var_cvar(r, 0.95)
    assert out["var"] == pytest.approx(-0.02)
    assert out["cvar"] == pytest.approx(-0.02)
    assert out["n_tail_days"] >= 5


def test_cvar_never_above_var():
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0.0004, 0.012, 1500))
    for level in (0.95, 0.99):
        out = historical_var_cvar(r, level)
        assert out["cvar"] <= out["var"] + 1e-12
        assert out["var"] < 0


def test_parametric_var_close_for_normal_data():
    rng = np.random.default_rng(7)
    r = pd.Series(rng.normal(0.0, 0.01, 20000))
    hist = historical_var_cvar(r, 0.95)["var"]
    para = parametric_var(r, 0.95)
    assert abs(hist - para) < 0.001


def test_rolling_sharpe_constant_growth():
    idx = pd.bdate_range("2022-01-03", periods=300)
    r = pd.Series(0.001, index=idx)
    rs = rolling_sharpe(r, window=252)
    # Zero volatility in the window: Sharpe is inf or undefined; use a
    # noisy but always positive series instead for a finite check.
    r2 = pd.Series(0.001 + 0.0001 * np.sin(np.arange(300)), index=idx)
    rs2 = rolling_sharpe(r2, window=252)
    assert len(rs2) == 300 - 252 + 1
    assert (rs2 > 0).all()


def test_drawdown_detail_with_recovery():
    idx = pd.bdate_range("2022-01-03", periods=6)
    # Equity: 1.0, 1.10, 0.88, 0.968, 1.10, 1.21
    rets = pd.Series([0.0, 0.10, -0.20, 0.10, 0.13636363636363635,
                      0.10], index=idx)
    d = drawdown_detail(rets)
    assert d["max_drawdown"] == pytest.approx(-0.20)
    assert d["peak_date"] == str(idx[1].date())
    assert d["trough_date"] == str(idx[2].date())
    assert d["recovery_date"] == str(idx[4].date())
    assert d["days_peak_to_trough"] == 1
    assert d["days_to_recover"] == 2
    assert d["days_under_water"] == 3


def test_drawdown_detail_unrecovered():
    idx = pd.bdate_range("2022-01-03", periods=4)
    rets = pd.Series([0.05, -0.30, 0.02, 0.01], index=idx)
    d = drawdown_detail(rets)
    assert d["max_drawdown"] == pytest.approx(-0.30)
    assert d["recovery_date"] is None
    assert d["days_to_recover"] is None


def test_risk_report_shape():
    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2021-01-04", periods=600)
    a = pd.Series(rng.normal(0.0004, 0.01, 600), index=idx)
    b = pd.Series(rng.normal(0.0005, 0.016, 600), index=idx)
    rep = risk_report(a, b)
    for name in ("strategy", "buy_and_hold"):
        assert "var_95" in rep[name] and "var_99" in rep[name]
        assert rep[name]["rolling_sharpe_252"]["n_windows"] == 600 - 252 + 1
        assert rep[name]["drawdown"]["max_drawdown"] < 0
