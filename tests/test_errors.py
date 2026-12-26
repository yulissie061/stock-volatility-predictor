import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from errors import group_scores, regime_labels


def _frame():
    idx = pd.bdate_range("2022-01-03", periods=6)
    return pd.DataFrame({
        "ticker": ["AAA"] * 3 + ["BBB"] * 3,
        "realized": [0.10, 0.20, 0.30, 0.10, 0.10, 0.10],
        "lightgbm": [0.10, 0.20, 0.30, 0.12, 0.12, 0.12],
        "garch": [0.15, 0.15, 0.15, 0.10, 0.10, 0.10],
        "trailing_rv_21": [0.10, 0.20, 0.30, 0.10, 0.20, 0.30],
    }, index=idx)


def test_group_scores_perfect_and_biased():
    out = group_scores(_frame(), "ticker")
    assert out["AAA"]["lightgbm"]["rmse"] == pytest.approx(0.0)
    assert out["AAA"]["lightgbm"]["bias"] == pytest.approx(0.0)
    assert out["BBB"]["lightgbm"]["bias"] == pytest.approx(0.02)
    assert out["BBB"]["garch"]["rmse"] == pytest.approx(0.0)
    assert out["AAA"]["n_rows"] == 3
    assert out["AAA"]["mean_realized"] == pytest.approx(0.20)


def test_group_scores_drops_nan_per_model():
    f = _frame()
    f.loc[f.index[0], "garch"] = np.nan
    out = group_scores(f, "ticker")
    assert out["AAA"]["garch"]["n"] == 2
    assert out["AAA"]["lightgbm"]["n"] == 3


def test_regime_labels_terciles():
    s = pd.Series(np.arange(1, 91, dtype=float) / 100.0)
    labels, th = regime_labels(s)
    assert th["low_max"] == pytest.approx(0.30, abs=0.011)
    assert th["mid_max"] == pytest.approx(0.60, abs=0.011)
    assert (labels == "low").sum() == 30
    assert (labels == "mid").sum() == 30
    assert (labels == "high").sum() == 30


def test_regime_labels_fixed_thresholds():
    s = pd.Series([0.05, 0.15, 0.25, 0.35] * 10)
    labels, th = regime_labels(s, {"low_max": 0.10, "mid_max": 0.20})
    assert list(labels[:4]) == ["low", "mid", "high", "high"]


def test_regime_labels_rejects_short_series():
    with pytest.raises(ValueError):
        regime_labels(pd.Series([0.1] * 10))
