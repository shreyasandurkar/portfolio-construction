from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd


def ensure_directories(*paths: Path) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def winsorize_series(series: pd.Series, lower: float = 0.05, upper: float = 0.95) -> pd.Series:
    if series.dropna().empty:
        return series
    clipped = series.clip(series.quantile(lower), series.quantile(upper))
    return clipped


def zscore_series(series: pd.Series) -> pd.Series:
    std = series.std(ddof=0)
    if pd.isna(std) or math.isclose(std, 0.0):
        return pd.Series(0.0, index=series.index)
    return (series - series.mean()) / std


def annualize_return(monthly_returns: pd.Series) -> float:
    compounded = (1.0 + monthly_returns.fillna(0.0)).prod()
    periods = max(len(monthly_returns.dropna()), 1)
    return compounded ** (12.0 / periods) - 1.0


def annualize_vol(monthly_returns: pd.Series) -> float:
    return monthly_returns.std(ddof=0) * np.sqrt(12.0)


def sharpe_ratio(monthly_returns: pd.Series, risk_free: pd.Series | None = None) -> float:
    excess = monthly_returns if risk_free is None else monthly_returns.sub(risk_free.reindex(monthly_returns.index).fillna(0.0))
    volatility = annualize_vol(excess)
    if math.isclose(volatility, 0.0):
        return 0.0
    return annualize_return(excess) / volatility


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1.0 + returns.fillna(0.0)).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    return float(drawdown.min())


def calmar_ratio(returns: pd.Series) -> float:
    drawdown = abs(max_drawdown(returns))
    if math.isclose(drawdown, 0.0):
        return 0.0
    return annualize_return(returns) / drawdown


def rolling_sharpe(returns: pd.Series, window: int) -> pd.Series:
    return returns.rolling(window).apply(lambda x: sharpe_ratio(pd.Series(x)), raw=False)


def month_end_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.to_datetime(index).to_period("M").to_timestamp("M")
