from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yfinance as yf

from .analytics import save_outputs, summarize_backtest
from .config import ProjectConfig
from .data import extract_close_prices, load_or_download_market_data
from .factors import FACTOR_COLUMNS, estimate_regime_premia, run_fama_macbeth
from .optimizer import build_efficient_frontier, build_expected_returns, optimize_portfolio, shrink_covariance
from .regime import fit_garch_regimes
from .report import generate_report
from .utils import ensure_directories


def run_pipeline(config: ProjectConfig) -> dict[str, pd.DataFrame | pd.Series]:
    ensure_directories(config.data_dir, config.output_dir)
    bundle = load_or_download_market_data(config)

    daily_market_prices = yf.download(
        config.market_symbol,
        start=config.start_date,
        end=config.end_date,
        auto_adjust=True,
        progress=False,
        actions=False,
    )
    daily_market_prices = extract_close_prices(daily_market_prices, ticker=config.market_symbol)
    daily_market_returns = daily_market_prices.pct_change().dropna()
    regime_result = fit_garch_regimes(daily_market_returns, config.high_vol_percentile)

    signals = bundle.signals.copy()
    available_dates = sorted(set(signals.index.get_level_values("date")))
    start_idx = max(config.estimation_window, config.covariance_window)

    weight_history: list[pd.Series] = []
    realized_returns: list[pd.Series] = []
    equal_weight_returns: list[pd.Series] = []
    factor_contributions: list[pd.Series] = []
    frontier = None

    for idx in range(start_idx, len(available_dates) - 1):
        as_of_date = available_dates[idx]
        next_date = available_dates[idx + 1]
        train_dates = available_dates[idx - config.estimation_window : idx]
        covariance_dates = available_dates[idx - config.covariance_window : idx]

        train_signals = signals.loc[signals.index.get_level_values("date").isin(train_dates)]
        fmb_result = run_fama_macbeth(train_signals, config.min_cross_section)
        regime_premia = estimate_regime_premia(fmb_result.lambdas, regime_result.monthly_regime, fmb_result.summary)

        exposure_frame = signals.xs(as_of_date, level="date").dropna(subset=FACTOR_COLUMNS)
        returns_window = bundle.monthly_returns.loc[covariance_dates]
        covariance = shrink_covariance(returns_window[exposure_frame.index].dropna(axis=1, how="any"))
        exposure_frame = exposure_frame.loc[covariance.index]

        regime_label = int(regime_result.monthly_regime.reindex([as_of_date]).ffill().iloc[0])
        expected_returns = build_expected_returns(exposure_frame, regime_label, regime_premia, config)
        optimization = optimize_portfolio(expected_returns, covariance, config.risk_aversion)
        if frontier is None:
            frontier = build_efficient_frontier(expected_returns, covariance, config.frontier_points).points

        next_month_returns = bundle.monthly_returns.loc[next_date, optimization.weights.index].fillna(0.0)
        turnover = 0.0
        if weight_history:
            prior = weight_history[-1].reindex(optimization.weights.index).fillna(0.0)
            turnover = (optimization.weights - prior).abs().sum()
        realized = float(optimization.weights @ next_month_returns) - config.transaction_cost_bps / 10000.0 * turnover
        equal_weight = float(next_month_returns.mean())

        factor_series = exposure_frame[FACTOR_COLUMNS].mul(optimization.weights, axis=0).sum(axis=0)
        factor_lambda = regime_premia["high_vol" if regime_label == 1 else "low_vol"].reindex(FACTOR_COLUMNS).fillna(0.0)
        factor_contribution = (factor_series * factor_lambda).rename(next_date)

        weight_history.append(optimization.weights.rename(next_date))
        realized_returns.append(pd.Series(realized, index=[next_date], name="strategy"))
        equal_weight_returns.append(pd.Series(equal_weight, index=[next_date], name="equal_weight"))
        factor_contributions.append(factor_contribution)

    if frontier is None:
        raise ValueError("Backtest did not generate any optimization window.")

    strategy_returns = pd.concat(realized_returns).sort_index()
    equal_weight_series = pd.concat(equal_weight_returns).sort_index()
    factor_contribution_frame = pd.DataFrame(factor_contributions).sort_index()
    weights_frame = pd.DataFrame(weight_history).sort_index().fillna(0.0)

    artifacts = summarize_backtest(
        strategy_returns=strategy_returns,
        equal_weight_returns=equal_weight_series,
        market_returns=bundle.market_returns,
        regimes=regime_result.monthly_regime,
        factor_contributions=factor_contribution_frame,
        config=config,
    )

    fmb_full = run_fama_macbeth(signals, config.min_cross_section)
    fmb_full.lambdas.to_csv(config.output_dir / "fama_macbeth_lambdas.csv")
    fmb_full.summary.to_csv(config.output_dir / "fama_macbeth_summary.csv")
    pd.DataFrame(
        {
            "monthly_variance": regime_result.monthly_variance,
            "regime": regime_result.monthly_regime,
        }
    ).to_csv(config.output_dir / "volatility_regimes.csv")

    save_outputs(
        output_dir=config.output_dir,
        performance_summary=artifacts.performance_summary,
        regime_summary=artifacts.regime_summary,
        factor_attribution=artifacts.factor_attribution,
        frontier=frontier,
        rolling_sharpe_frame=artifacts.rolling_sharpe,
        weight_history=weights_frame,
        strategy_returns=strategy_returns,
        equal_weight_returns=equal_weight_series,
        market_returns=bundle.market_returns,
        volatility_regimes=pd.DataFrame(
            {
                "monthly_variance": regime_result.monthly_variance,
                "regime": regime_result.monthly_regime,
            }
        ),
        lambda_frame=fmb_full.lambdas,
    )

    return {
        "performance_summary": artifacts.performance_summary,
        "regime_summary": artifacts.regime_summary,
        "factor_attribution": artifacts.factor_attribution,
        "rolling_sharpe": artifacts.rolling_sharpe,
        "weight_history": weights_frame,
        "frontier": frontier,
        "lambda_summary": fmb_full.summary,
    }


def _run_report(config: ProjectConfig, results: dict) -> None:
    generate_report(
        output_dir=config.output_dir,
        performance_summary=results["performance_summary"],
        regime_summary=results["regime_summary"],
        factor_attribution=results["factor_attribution"],
        lambda_summary=results["lambda_summary"],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the factor regime portfolio project.")
    parser.add_argument("--project-root", default=str(Path.cwd()))
    parser.add_argument("--small-universe", action="store_true", help="Use a smaller ticker subset for a faster smoke test.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ProjectConfig.from_root(args.project_root)
    if args.small_universe:
        config.tickers = config.tickers[:25]
        config.small_universe_mode = True
        config.min_cross_section = 12
    results = run_pipeline(config)
    _run_report(config, results)
    print(results["performance_summary"])
    print(results["regime_summary"])
    print(f"\nReport saved to: {config.output_dir / 'portfolio_report.html'}")


if __name__ == "__main__":
    main()
