from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from .config import ProjectConfig
from .utils import annualize_return, annualize_vol, calmar_ratio, max_drawdown, rolling_sharpe, sharpe_ratio


@dataclass(slots=True)
class BacktestArtifacts:
    performance_summary: pd.DataFrame
    regime_summary: pd.DataFrame
    factor_attribution: pd.DataFrame
    rolling_sharpe: pd.DataFrame


def summarize_backtest(
    strategy_returns: pd.Series,
    equal_weight_returns: pd.Series,
    market_returns: pd.Series,
    regimes: pd.Series,
    factor_contributions: pd.DataFrame,
    config: ProjectConfig,
) -> BacktestArtifacts:
    summary = pd.DataFrame(
        {
            "strategy": _performance_row(strategy_returns),
            "equal_weight": _performance_row(equal_weight_returns),
            "market": _performance_row(market_returns.reindex(strategy_returns.index).fillna(0.0)),
        }
    ).T

    aligned_regimes = regimes.reindex(strategy_returns.index).ffill()
    regime_rows = []
    for regime_value, label in [(0, "low_vol"), (1, "high_vol")]:
        subset = strategy_returns.loc[aligned_regimes[aligned_regimes == regime_value].index]
        if subset.empty:
            continue
        row = _performance_row(subset)
        row.name = label
        regime_rows.append(row)
    regime_summary = pd.DataFrame(regime_rows)

    rolling = pd.DataFrame(
        {
            "strategy": rolling_sharpe(strategy_returns, config.rolling_sharpe_window),
            "equal_weight": rolling_sharpe(equal_weight_returns, config.rolling_sharpe_window),
            "market": rolling_sharpe(market_returns.reindex(strategy_returns.index).fillna(0.0), config.rolling_sharpe_window),
            "regime": aligned_regimes,
        }
    )
    attribution = factor_contributions.sum().to_frame(name="total_contribution")
    attribution["share"] = attribution["total_contribution"] / attribution["total_contribution"].sum()
    return BacktestArtifacts(summary, regime_summary, attribution, rolling)


def save_outputs(
    output_dir: Path,
    performance_summary: pd.DataFrame,
    regime_summary: pd.DataFrame,
    factor_attribution: pd.DataFrame,
    frontier: pd.DataFrame,
    rolling_sharpe_frame: pd.DataFrame,
    weight_history: pd.DataFrame,
    *,
    strategy_returns: pd.Series | None = None,
    equal_weight_returns: pd.Series | None = None,
    market_returns: pd.Series | None = None,
    volatility_regimes: pd.DataFrame | None = None,
    lambda_frame: pd.DataFrame | None = None,
) -> None:
    performance_summary.to_csv(output_dir / "performance_summary.csv")
    regime_summary.to_csv(output_dir / "regime_sharpe_summary.csv")
    factor_attribution.to_csv(output_dir / "factor_attribution.csv")
    frontier.to_csv(output_dir / "efficient_frontier.csv", index=False)
    rolling_sharpe_frame.to_csv(output_dir / "rolling_sharpe.csv")
    weight_history.to_csv(output_dir / "weight_history.csv")

    sns.set_theme(style="whitegrid")
    _PALETTE = sns.color_palette("tab10")

    # ── 1. Efficient frontier ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        frontier["expected_volatility"],
        frontier["expected_return"],
        marker="o",
        color=_PALETTE[0],
        linewidth=2,
    )
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=1))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=1))
    ax.set_xlabel("Expected volatility (monthly)")
    ax.set_ylabel("Expected return (monthly)")
    ax.set_title("Mean-Variance Efficient Frontier")
    plt.tight_layout()
    plt.savefig(output_dir / "efficient_frontier.png", dpi=180)
    plt.close()

    # ── 2. Factor attribution ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4.5))
    vals = factor_attribution["total_contribution"].sort_values()
    colors = [_PALETTE[2] if v >= 0 else _PALETTE[3] for v in vals]
    vals.plot(kind="barh", ax=ax, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Brinson Factor Attribution – Total Contribution")
    ax.set_xlabel("Contribution to portfolio return")
    plt.tight_layout()
    plt.savefig(output_dir / "factor_attribution.png", dpi=180)
    plt.close()

    # ── 3. Rolling Sharpe with regime shading ───────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))
    if "regime" in rolling_sharpe_frame.columns:
        _shade_regimes(ax, rolling_sharpe_frame["regime"])
    ax.plot(rolling_sharpe_frame.index, rolling_sharpe_frame["strategy"], label="Strategy", linewidth=2, color=_PALETTE[0])
    ax.plot(rolling_sharpe_frame.index, rolling_sharpe_frame["equal_weight"], label="Equal weight", alpha=0.8, color=_PALETTE[1])
    ax.plot(rolling_sharpe_frame.index, rolling_sharpe_frame["market"], label="Market", alpha=0.8, color=_PALETTE[2])
    ax.axhline(0, color="black", linewidth=0.6, linestyle="--")
    ax.set_title("Rolling 12-Month Sharpe Ratio (red shading = high-vol regime)")
    ax.set_ylabel("Sharpe ratio")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "rolling_sharpe.png", dpi=180)
    plt.close()

    # ── 4. Weight heatmap ────────────────────────────────────────────────────
    if not weight_history.empty:
        top_tickers = weight_history.mean().nlargest(20).index
        focus = weight_history[top_tickers]
        date_labels = [d.strftime("%Y-%m") for d in focus.index]
        fig, ax = plt.subplots(figsize=(14, 6))
        sns.heatmap(
            focus.T,
            ax=ax,
            cmap="YlGnBu",
            xticklabels=max(1, len(date_labels) // 12),
            cbar_kws={"label": "Weight"},
        )
        ax.set_xticklabels(
            [date_labels[i] for i in range(0, len(date_labels), max(1, len(date_labels) // 12))],
            rotation=45,
            ha="right",
            fontsize=8,
        )
        ax.set_title("Rolling Portfolio Weights – Top 20 Holdings")
        ax.set_ylabel("Ticker")
        plt.tight_layout()
        plt.savefig(output_dir / "weight_heatmap.png", dpi=180)
        plt.close()

    # ── 5. Cumulative returns ────────────────────────────────────────────────
    if strategy_returns is not None and equal_weight_returns is not None and market_returns is not None:
        _plot_cumulative_returns(
            strategy_returns,
            equal_weight_returns,
            market_returns,
            rolling_sharpe_frame.get("regime") if "regime" in rolling_sharpe_frame.columns else None,
            output_dir,
        )
        _plot_drawdown(strategy_returns, equal_weight_returns, market_returns, output_dir)

    # ── 6. GARCH conditional volatility ──────────────────────────────────────
    if volatility_regimes is not None:
        _plot_garch_volatility(volatility_regimes, output_dir)

    # ── 7. Factor premia evolution ────────────────────────────────────────────
    if lambda_frame is not None and not lambda_frame.empty:
        _plot_factor_premia(lambda_frame, output_dir)

    # ── 8. Regime-conditional Sharpe bar chart ────────────────────────────────
    if not regime_summary.empty:
        _plot_regime_sharpe(regime_summary, output_dir)


# ── Helper: shade high-vol periods ──────────────────────────────────────────
def _shade_regimes(ax: plt.Axes, regime: pd.Series) -> None:
    in_high = False
    start = None
    for date, val in regime.items():
        if val == 1 and not in_high:
            start = date
            in_high = True
        elif val != 1 and in_high:
            ax.axvspan(start, date, alpha=0.12, color="tomato", zorder=0)
            in_high = False
    if in_high and start is not None:
        ax.axvspan(start, regime.index[-1], alpha=0.12, color="tomato", zorder=0)


def _plot_cumulative_returns(
    strategy: pd.Series,
    equal_weight: pd.Series,
    market: pd.Series,
    regime: pd.Series | None,
    output_dir: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    if regime is not None:
        _shade_regimes(ax, regime.reindex(strategy.index).ffill())
    ew_aligned = equal_weight.reindex(strategy.index).fillna(0.0)
    mkt_aligned = market.reindex(strategy.index).fillna(0.0)
    cum_s = (1 + strategy).cumprod()
    cum_ew = (1 + ew_aligned).cumprod()
    cum_mkt = (1 + mkt_aligned).cumprod()
    ax.plot(cum_s.index, cum_s, label="Strategy", linewidth=2)
    ax.plot(cum_ew.index, cum_ew, label="Equal Weight", alpha=0.85)
    ax.plot(cum_mkt.index, cum_mkt, label="Market (SPY)", alpha=0.85)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v:.2f}"))
    ax.set_title("Cumulative Returns – Growth of $1 (red shading = high-vol regime)")
    ax.set_ylabel("Growth of $1")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "cumulative_returns.png", dpi=180)
    plt.close()


def _plot_drawdown(
    strategy: pd.Series,
    equal_weight: pd.Series,
    market: pd.Series,
    output_dir: Path,
) -> None:
    def _dd(r: pd.Series) -> pd.Series:
        wealth = (1 + r.fillna(0)).cumprod()
        return wealth / wealth.cummax() - 1

    fig, ax = plt.subplots(figsize=(12, 5))
    ew_aligned = equal_weight.reindex(strategy.index).fillna(0.0)
    mkt_aligned = market.reindex(strategy.index).fillna(0.0)
    ax.fill_between(strategy.index, _dd(strategy), 0, alpha=0.5, label="Strategy")
    ax.plot(strategy.index, _dd(ew_aligned), label="Equal Weight", alpha=0.8)
    ax.plot(strategy.index, _dd(mkt_aligned), label="Market (SPY)", alpha=0.8)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.set_title("Drawdown (Underwater Equity Curve)")
    ax.set_ylabel("Drawdown")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "drawdown.png", dpi=180)
    plt.close()


def _plot_garch_volatility(volatility_regimes: pd.DataFrame, output_dir: Path) -> None:
    if "monthly_variance" not in volatility_regimes.columns:
        return
    vol = np.sqrt(volatility_regimes["monthly_variance"]) * np.sqrt(12)  # annualised
    fig, ax = plt.subplots(figsize=(12, 5))
    if "regime" in volatility_regimes.columns:
        _shade_regimes(ax, volatility_regimes["regime"])
    ax.plot(vol.index, vol, linewidth=1.5, color="steelblue", label="Annualised vol (GARCH)")
    threshold = vol.median()
    ax.axhline(threshold, color="firebrick", linestyle="--", linewidth=1, label=f"Median ({threshold:.1%})")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.set_title("GARCH(1,1) Conditional Volatility with Regime Labels")
    ax.set_ylabel("Annualised volatility")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "garch_volatility.png", dpi=180)
    plt.close()


def _plot_factor_premia(lambda_frame: pd.DataFrame, output_dir: Path) -> None:
    rolling_mean = lambda_frame.rolling(12, min_periods=6).mean()
    fig, axes = plt.subplots(len(lambda_frame.columns), 1, figsize=(12, 3 * len(lambda_frame.columns)), sharex=True)
    if len(lambda_frame.columns) == 1:
        axes = [axes]
    palette = sns.color_palette("tab10")
    for ax, (col, color) in zip(axes, zip(lambda_frame.columns, palette)):
        ax.bar(lambda_frame.index, lambda_frame[col], color=color, alpha=0.35, width=20, label="Monthly λ")
        ax.plot(rolling_mean.index, rolling_mean[col], color=color, linewidth=2, label="12-month rolling mean")
        ax.axhline(0, color="black", linewidth=0.6)
        mean_val = lambda_frame[col].mean()
        ax.axhline(mean_val, color=color, linewidth=1, linestyle="--", label=f"Full-sample mean ({mean_val:.4f})")
        ax.set_ylabel(f"λ – {col}")
        ax.legend(fontsize=7, loc="upper right")
    axes[-1].set_xlabel("Date")
    fig.suptitle("Fama-MacBeth Monthly Factor Premia (λ)", fontsize=13)
    plt.tight_layout()
    plt.savefig(output_dir / "factor_premia.png", dpi=180)
    plt.close()


def _plot_regime_sharpe(regime_summary: pd.DataFrame, output_dir: Path) -> None:
    if "sharpe" not in regime_summary.columns:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["steelblue" if idx == "low_vol" else "tomato" for idx in regime_summary.index]
    regime_summary["sharpe"].plot(kind="barh", ax=ax, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Annualised Sharpe ratio")
    ax.set_title("Strategy Sharpe Ratio by Volatility Regime")
    labels = {"low_vol": "Low-vol regime", "high_vol": "High-vol regime"}
    ax.set_yticklabels([labels.get(t.get_text(), t.get_text()) for t in ax.get_yticklabels()])
    plt.tight_layout()
    plt.savefig(output_dir / "regime_sharpe.png", dpi=180)
    plt.close()


def _performance_row(returns: pd.Series) -> pd.Series:
    return pd.Series(
        {
            "annual_return": annualize_return(returns),
            "annual_volatility": annualize_vol(returns),
            "sharpe": sharpe_ratio(returns),
            "max_drawdown": max_drawdown(returns),
            "calmar": calmar_ratio(returns),
        }
    )
