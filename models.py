"""Models: LightGBM regressor and a GARCH(1,1) benchmark.

GARCH scaling, documented once and used consistently: the GARCH(1,1) is
fit on daily returns in percent. Its analytic h step ahead variance
forecasts (in percent squared) are averaged over the 21 day horizon,
converted back to decimal variance by dividing by 100**2, and annualized
by multiplying by 252 and taking the square root. That gives an
annualized volatility directly comparable to the target, which is the
annualized standard deviation of daily returns over the same 21 days.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from arch import arch_model

from features import ALL_FEATURE_COLUMNS, DEFAULT_FEATURE_COLUMNS, HORIZON, TRADING_DAYS

LGB_PARAMS = dict(
    objective="regression",
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=42,
    n_jobs=4,
    verbose=-1,
)


def train_lightgbm(train_df, params=None, feature_columns=None):
    cols = list(feature_columns) if feature_columns is not None else list(DEFAULT_FEATURE_COLUMNS)
    merged = dict(LGB_PARAMS)
    if params:
        merged.update(params)
    model = lgb.LGBMRegressor(**merged)
    model.fit(train_df[cols], train_df["target_rv_21"])
    return model


def arch_forecast_series(returns, test_index, vol="Garch", p=1, o=0, q=1,
                         refit_every=HORIZON, window=1000):
    """Walk forward ARCH family annualized vol forecasts for test dates.

    The model is refit every `refit_every` trading days on the trailing
    `window` days of returns ending the day before the forecast block.
    Each refit produces one 21 day horizon forecast, which is applied to
    every day of the following block, since the target for each of those
    days is the realized vol over its own next 21 days and the forecast
    made at the block start is the information available then. To keep
    the mapping strictly out of sample, the forecast for a block
    starting at date s is fit only on returns up to the day before s.
    The same percent scaling as the GARCH(1,1) benchmark applies to
    every variant: fit on returns in percent, average the 21 analytic
    daily variance forecasts (percent squared), convert back to decimal
    variance, annualize. A block whose fit fails is left NaN rather
    than filled with anything else.
    """
    returns = returns.dropna()
    preds = pd.Series(index=test_index, dtype=float)
    test_dates = list(test_index)
    for block_start in range(0, len(test_dates), refit_every):
        block = test_dates[block_start:block_start + refit_every]
        s = block[0]
        hist = returns.loc[:s].iloc[:-1].tail(window)
        if len(hist) < 250:
            continue
        try:
            am = arch_model(hist * 100.0, mean="Zero", vol=vol, p=p, o=o, q=q)
            res = am.fit(disp="off")
            if vol == "EGARCH":
                # The arch package has no analytic multi step forecast
                # for EGARCH; use its simulation forecast with a fixed
                # seed so results are reproducible.
                fc = res.forecast(horizon=HORIZON, method="simulation",
                                  simulations=1000,
                                  random_state=np.random.RandomState(42),
                                  reindex=False)
            else:
                fc = res.forecast(horizon=HORIZON, reindex=False)
            daily_var_pct = fc.variance.values[-1]  # 21 daily variances, pct^2
            ann_vol = np.sqrt(daily_var_pct.mean() / 100.0 ** 2 * TRADING_DAYS)
        except Exception:
            continue
        preds.loc[block] = ann_vol
    return preds


def garch_forecast_series(returns, test_index, refit_every=HORIZON,
                          window=1000):
    """GARCH(1,1): the original benchmark, unchanged."""
    return arch_forecast_series(returns, test_index, vol="Garch", p=1, o=0,
                                q=1, refit_every=refit_every, window=window)


def egarch_forecast_series(returns, test_index, refit_every=HORIZON,
                           window=1000):
    """EGARCH(1,1,1): log variance dynamics with a leverage term."""
    return arch_forecast_series(returns, test_index, vol="EGARCH", p=1, o=1,
                                q=1, refit_every=refit_every, window=window)


def gjr_garch_forecast_series(returns, test_index, refit_every=HORIZON,
                              window=1000):
    """GJR-GARCH(1,1,1): GARCH with an asymmetry (leverage) term."""
    return arch_forecast_series(returns, test_index, vol="Garch", p=1, o=1,
                                q=1, refit_every=refit_every, window=window)
