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

from features import FEATURE_COLUMNS, HORIZON, TRADING_DAYS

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


def train_lightgbm(train_df):
    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(train_df[FEATURE_COLUMNS], train_df["target_rv_21"])
    return model


def garch_forecast_series(returns, test_index, refit_every=HORIZON,
                          window=1000):
    """Walk forward GARCH(1,1) annualized vol forecasts for test dates.

    The model is refit every `refit_every` trading days on the trailing
    `window` days of returns ending the day before the forecast block.
    Each refit produces one 21 day horizon forecast, which is applied to
    every day of the following block, since the target for each of those
    days is the realized vol over its own next 21 days and the GARCH
    forecast made at the block start is the information available then.
    To keep the mapping strictly out of sample, the forecast for a block
    starting at date s is fit only on returns up to the day before s.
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
        am = arch_model(hist * 100.0, mean="Zero", vol="Garch", p=1, q=1)
        res = am.fit(disp="off")
        fc = res.forecast(horizon=HORIZON, reindex=False)
        daily_var_pct = fc.variance.values[-1]  # 21 daily variances, pct^2
        ann_vol = np.sqrt(daily_var_pct.mean() / 100.0 ** 2 * TRADING_DAYS)
        preds.loc[block] = ann_vol
    return preds
