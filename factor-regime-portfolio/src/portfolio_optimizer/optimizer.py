from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from .config import ProjectConfig
from .factors import FACTOR_COLUMNS


@dataclass(slots=True)
class OptimizationResult:
    weights: pd.Series
    expected_return: float
    expected_volatility: float
    utility: float


@dataclass(slots=True)
class FrontierResult:
    points: pd.DataFrame


def shrink_covariance(returns_window: pd.DataFrame) -> pd.DataFrame:
    clean = returns_window.dropna(axis=1, how="any")
    if clean.shape[1] < 2:
        raise ValueError("Not enough assets with complete covariance history.")
    model = LedoitWolf().fit(clean)
    covariance = pd.DataFrame(model.covariance_, index=clean.columns, columns=clean.columns)
    return covariance


def build_expected_returns(
    exposure_frame: pd.DataFrame,
    regime_label: int,
    regime_premia: dict[str, pd.Series],
    config: ProjectConfig,
) -> pd.Series:
    label = "high_vol" if regime_label == 1 else "low_vol"
    premia = regime_premia[label].reindex(FACTOR_COLUMNS).fillna(0.0)
    tilts = config.high_vol_tilt if regime_label == 1 else config.low_vol_tilt
    tilted_premia = pd.Series({factor: premia.get(factor, 0.0) * tilts.get(factor, 1.0) for factor in FACTOR_COLUMNS})
    mu = exposure_frame[FACTOR_COLUMNS].fillna(0.0).mul(tilted_premia, axis=1).sum(axis=1)
    return mu.rename("expected_return")


def optimize_portfolio(expected_returns: pd.Series, covariance: pd.DataFrame, risk_aversion: float) -> OptimizationResult:
    assets = covariance.index.intersection(expected_returns.index)
    expected_returns = expected_returns.reindex(assets)
    covariance = covariance.reindex(index=assets, columns=assets)

    n_assets = len(assets)
    initial = np.full(n_assets, 1.0 / n_assets)
    bounds = [(0.0, 1.0) for _ in range(n_assets)]
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    mu = expected_returns.to_numpy()
    sigma = covariance.to_numpy()

    def objective(weights: np.ndarray) -> float:
        ret = weights @ mu
        var = weights @ sigma @ weights
        return -(ret - 0.5 * risk_aversion * var)

    solution = minimize(objective, initial, method="SLSQP", bounds=bounds, constraints=constraints)
    if not solution.success:
        raise ValueError(f"Optimization failed: {solution.message}")

    weights = pd.Series(solution.x, index=assets, name="weight")
    expected_portfolio_return = float(weights @ expected_returns)
    expected_volatility = float(np.sqrt(weights.to_numpy() @ sigma @ weights.to_numpy()))
    utility = expected_portfolio_return - 0.5 * risk_aversion * expected_volatility**2
    return OptimizationResult(weights, expected_portfolio_return, expected_volatility, utility)


def build_efficient_frontier(
    expected_returns: pd.Series,
    covariance: pd.DataFrame,
    frontier_points: int,
) -> FrontierResult:
    gamma_grid = np.geomspace(0.5, 20.0, frontier_points)
    rows: list[dict[str, float]] = []
    for gamma in gamma_grid:
        result = optimize_portfolio(expected_returns, covariance, gamma)
        rows.append(
            {
                "risk_aversion": gamma,
                "expected_return": result.expected_return,
                "expected_volatility": result.expected_volatility,
                "utility": result.utility,
            }
        )
    return FrontierResult(pd.DataFrame(rows))
