from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from arch import arch_model


@dataclass(slots=True)
class RegimeResult:
    conditional_volatility: pd.Series
    monthly_variance: pd.Series
    monthly_regime: pd.Series


def fit_garch_regimes(daily_market_returns: pd.Series, high_vol_percentile: float = 0.5) -> RegimeResult:
    scaled_returns = daily_market_returns.dropna() * 100.0
    model = arch_model(scaled_returns, vol="Garch", p=1, q=1, dist="normal", mean="constant")
    fit = model.fit(disp="off")
    conditional_vol = fit.conditional_volatility / 100.0
    conditional_vol.index = pd.to_datetime(conditional_vol.index)
    monthly_vol = conditional_vol.resample("ME").last()
    monthly_vol.index = monthly_vol.index.to_period("M").to_timestamp("M")
    monthly_variance = monthly_vol.pow(2)
    threshold = monthly_variance.quantile(high_vol_percentile)
    regimes = (monthly_variance >= threshold).astype(int).rename("regime")
    return RegimeResult(conditional_vol.rename("daily_conditional_vol"), monthly_variance.rename("monthly_variance"), regimes)
