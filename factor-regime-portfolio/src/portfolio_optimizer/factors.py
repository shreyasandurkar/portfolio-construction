from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, t

FACTOR_COLUMNS = ["value", "momentum", "quality"]


@dataclass(slots=True)
class FamaMacBethResult:
    lambdas: pd.DataFrame
    summary: pd.DataFrame
    wald_stat: float
    wald_p_value: float


def run_fama_macbeth(signals: pd.DataFrame, min_cross_section: int) -> FamaMacBethResult:
    records: list[pd.Series] = []

    for date, frame in signals.groupby(level="date"):
        clean = frame.dropna(subset=FACTOR_COLUMNS + ["next_return"])
        if len(clean) < min_cross_section:
            continue
        x = sm.add_constant(clean[FACTOR_COLUMNS])
        y = clean["next_return"]
        model = sm.OLS(y, x).fit()
        records.append(pd.Series(model.params, name=date))

    if not records:
        raise ValueError("No valid cross-sectional regressions were estimated.")

    lambda_frame = pd.DataFrame(records).sort_index()
    if "const" in lambda_frame.columns:
        lambda_frame = lambda_frame.drop(columns="const")

    summary = _summarize_premia(lambda_frame)
    wald_stat, wald_p_value = multivariate_wald_test(lambda_frame)
    return FamaMacBethResult(lambda_frame, summary, wald_stat, wald_p_value)


def _summarize_premia(lambda_frame: pd.DataFrame) -> pd.DataFrame:
    mean_lambda = lambda_frame.mean()
    cov_lambda = lambda_frame.cov() / len(lambda_frame)
    shanken_scale = _shanken_scale(mean_lambda, cov_lambda)
    std_err = np.sqrt(np.diag(cov_lambda) * shanken_scale)
    t_stat = mean_lambda / std_err
    p_values = 2.0 * (1.0 - _student_cdf(np.abs(t_stat), max(len(lambda_frame) - 1, 1)))

    summary = pd.DataFrame(
        {
            "mean_premium": mean_lambda,
            "std_error": std_err,
            "t_stat": t_stat,
            "p_value": p_values,
            "significant_5pct": p_values < 0.05,
        }
    )
    return summary


def _shanken_scale(mean_lambda: pd.Series, covariance: pd.DataFrame) -> float:
    covariance_values = covariance.to_numpy()
    ridge = np.eye(covariance_values.shape[0]) * 1e-8
    inv_cov = np.linalg.pinv(covariance_values + ridge)
    scale = 1.0 + float(mean_lambda.to_numpy().T @ inv_cov @ mean_lambda.to_numpy())
    return max(scale, 1.0)


def multivariate_wald_test(lambda_frame: pd.DataFrame) -> tuple[float, float]:
    mean_vector = lambda_frame.mean().to_numpy()
    covariance = lambda_frame.cov().to_numpy() / len(lambda_frame)
    covariance = covariance + np.eye(covariance.shape[0]) * 1e-8
    wald = float(mean_vector.T @ np.linalg.pinv(covariance) @ mean_vector)
    p_value = float(1.0 - chi2.cdf(wald, df=lambda_frame.shape[1]))
    return wald, p_value


def estimate_regime_premia(
    lambda_frame: pd.DataFrame,
    regimes: pd.Series,
    summary: pd.DataFrame,
) -> dict[str, pd.Series]:
    aligned_regimes = regimes.reindex(lambda_frame.index).dropna()
    aligned_lambdas = lambda_frame.reindex(aligned_regimes.index)

    significant = summary.index[summary["significant_5pct"]].tolist()
    if not significant:
        significant = aligned_lambdas.columns.tolist()

    regime_premia: dict[str, pd.Series] = {}
    for regime_value, label in [(0, "low_vol"), (1, "high_vol")]:
        subset = aligned_lambdas.loc[aligned_regimes[aligned_regimes == regime_value].index, significant]
        if subset.empty:
            regime_premia[label] = aligned_lambdas[significant].mean()
        else:
            regime_premia[label] = subset.mean()
    return regime_premia


def _student_cdf(values: np.ndarray | pd.Series, dof: int) -> np.ndarray:
    return t.cdf(np.atleast_1d(values), dof)
