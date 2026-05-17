# Portfolio Construction Lab

A collection of end-to-end quantitative portfolio construction projects — each self-contained, fully backtested, and documented from first principles.

Every project here follows the same discipline: no look-ahead bias, walk-forward estimation, and rigorous statistical testing before any capital is allocated.

---

## Projects

### [factor-regime-portfolio](./factor-regime-portfolio/)

> Multi-factor equity portfolio with real-time volatility regime detection

A complete quantitative pipeline that identifies which factors (value, momentum, quality) are statistically priced each month using Fama-MacBeth regressions, detects the market's volatility regime in real time using a GARCH(1,1) model, and solves a long-only mean-variance optimisation with Ledoit-Wolf covariance shrinkage. Factor tilts shift dynamically between regimes — momentum is up-weighted in calm markets, quality in turbulent ones.

**Methods:** Fama-MacBeth · Shanken correction · GARCH(1,1) MLE · Ledoit-Wolf shrinkage · Mean-variance optimisation · Brinson attribution · Walk-forward backtest

**Stack:** Python · pandas · numpy · statsmodels · arch · scikit-learn · scipy · matplotlib · yfinance

**Key results (25-stock universe):**

| | Sharpe | Ann. Return | Max DD |
|---|---|---|---|
| Strategy | **1.55** | 24.1% | −15.6% |
| Equal Weight | 1.16 | 21.9% | −18.9% |
| Market (SPY) | 0.67 | 16.0% | −23.9% |

Regime-conditional Sharpe: **3.6× in low-vol** vs 0.33 in high-vol — the regime signal earns its keep.

→ [Full methodology & code](./factor-regime-portfolio/)

---

## Structure

```
portfolio-construction/
├── README.md                        ← you are here
└── factor-regime-portfolio/         ← Project 1
    ├── README.md                    ← deep-dive methodology
    ├── pyproject.toml
    └── src/
        └── portfolio_optimizer/
            ├── config.py            — universe, dates, hyper-parameters
            ├── data.py              — price download, French factors, signal panel
            ├── factors.py           — Fama-MacBeth, Shanken SE, Wald test
            ├── regime.py            — GARCH(1,1) fitting, regime labels
            ├── optimizer.py         — Ledoit-Wolf, mean-variance, frontier
            ├── analytics.py         — performance metrics, 9 charts
            ├── report.py            — self-contained HTML report generator
            ├── pipeline.py          — walk-forward loop, CLI entry point
            └── utils.py             — Sharpe, drawdown, Calmar helpers
```

---

## Running a Project

```bash
cd factor-regime-portfolio
pip install -e .

# Full run (100 stocks, ~10 min first run for data download)
run-portfolio-project

# Smoke test (25 stocks, ~2 min, warms the cache)
python -m portfolio_optimizer.pipeline --small-universe
```

Outputs are written to `factor-regime-portfolio/outputs/`. Open `portfolio_report.html` in any browser for the full self-contained research report with all charts embedded.

---

## Shared Principles

All projects in this repo follow the same rules:

- **Walk-forward only.** Every model is re-estimated using only data available at time *t*. Next-period returns are never used in any estimation step.
- **Statistical gating.** Factors or signals must pass significance tests before being used to build expected returns. No free lunches from data mining.
- **Regularisation before optimisation.** Raw sample covariances are never fed directly into an optimiser. Shrinkage or other regularisation is always applied.
- **Transaction costs.** Turnover is penalised at a realistic rate. A strategy that trades every stock every month is penalised accordingly.
- **Benchmark honesty.** Every strategy is compared to equal-weight and market-cap (SPY) benchmarks. Alpha is measured after costs.
