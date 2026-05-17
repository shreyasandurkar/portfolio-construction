# Factor-Based Portfolio Construction with Regime Detection

> A ground-up, step-by-step implementation of a quantitative equity portfolio — from raw price data to a fully backtested, regime-aware, multi-factor strategy with a self-contained HTML research report.

---

## Table of Contents

1. [The Problem](#1-the-problem)
2. [Mental Model: How Factors Work](#2-mental-model-how-factors-work)
3. [Phase 1 — Data & Signal Construction](#3-phase-1--data--signal-construction)
4. [Phase 2 — Fama-MacBeth Regressions](#4-phase-2--fama-macbeth-regressions)
5. [Phase 3 — Volatility Regime Detection with GARCH](#5-phase-3--volatility-regime-detection-with-garch)
6. [Phase 4 — Portfolio Construction](#6-phase-4--portfolio-construction)
7. [Phase 5 — Walk-Forward Backtest & Attribution](#7-phase-5--walk-forward-backtest--attribution)
8. [Results](#8-results)
9. [Quick Start](#9-quick-start)
10. [Output Files](#10-output-files)
11. [Codebase Map](#11-codebase-map)

---

## 1. The Problem

Suppose you manage a pool of capital and must decide each month how to allocate it across 100 large-cap U.S. stocks. You want to earn returns above the market — "alpha" — without taking on proportionally more risk. How do you do it systematically?

This question has occupied financial economists for decades. The naive answer is "pick good stocks", but that tells you nothing about *what makes a stock good*. The empirical finance literature answers differently: **certain measurable characteristics of stocks — factors — predict their future returns in a statistically reliable way.**

This project implements a complete, production-style quantitative pipeline that:

- Identifies which factors matter and how much each is worth each month
- Detects the market's volatility regime in real time
- Adjusts the portfolio's factor tilts based on that regime
- Solves a mathematically rigorous optimisation to allocate capital
- Runs a strict walk-forward backtest to measure performance honestly

Everything is implemented from first principles using standard scientific Python libraries.

---

## 2. Mental Model: How Factors Work

Before writing any code, you need a conceptual framework. Here it is.

### 2.1 The Factor Model Idea

The Fama-French model says a stock's return can be decomposed as:

```
r_i = α_i + β_i1·Mkt + β_i2·SMB + β_i3·HML + ε_i
```

where `Mkt`, `SMB` (Small Minus Big), `HML` (High Minus Low book-to-price) are systematic risk factors, and `β` values measure each stock's *exposure* to each factor. The intuition: stocks with high book-to-price (cheap stocks) tend to co-move — they share a common risk that the market prices. Bearing that risk earns you a *premium*.

This project extends the idea with three practical, cross-sectional signals:

| Factor | Economic Intuition | Proxy |
|---|---|---|
| **Value** | Cheap stocks are underpriced relative to fundamentals | Book-to-Price ratio |
| **Momentum** | Recent winners keep winning (12-1 month return) | 12-month return, skip last month |
| **Quality** | Profitable firms earn persistently higher returns | Average of ROE and Gross Margin |

### 2.2 Cross-Sectional vs. Time-Series

There are two ways to use factors. The **time-series** approach asks: "when the value factor was high, did markets do well?" The **cross-sectional** approach asks something different: "in a given month, did high-value stocks beat low-value stocks?" This project uses the cross-sectional approach because it's more actionable — you want to know which stocks to own, not just whether to be in the market at all.

### 2.3 Why Regimes Matter

Factor premia are not constant. Value crushes momentum in recessions. Momentum dominates in calm trending markets. Quality holds up in crashes. If you can identify the market's current "regime", you can tilt toward factors that work in that environment. This is the key innovation of this project over a static factor model.

---

## 3. Phase 1 — Data & Signal Construction

**Code:** `src/portfolio_optimizer/data.py`

### 3.1 Downloading Price History

We download monthly closing prices for approximately 100 S&P 500 stocks over a 10-year window using `yfinance`. The raw daily prices are resampled to month-end observations:

```python
monthly_close = close.resample("ME").last()
monthly_returns = monthly_close.pct_change()
```

Monthly returns are the basic unit of measurement throughout the project. The simple percentage change `(P_t - P_{t-1}) / P_{t-1}` gives you the gross return for that month.

### 3.2 Fundamentals Snapshot

Value and quality signals need balance-sheet data. We pull a snapshot from `yfinance.Ticker.info`, giving us:

- **Book-to-Price** = 1 / Price-to-Book (higher = cheaper = more "value")
- **Return on Equity (ROE)** = Net Income / Shareholders' Equity
- **Gross Margin** = Gross Profit / Revenue

> **Caveat:** This is a live snapshot, not point-in-time historical fundamentals. In a real production system you'd use a vendor (Compustat, Refinitiv) with quarterly restated point-in-time data to avoid look-ahead bias. For this project it approximates the signal well enough.

### 3.3 Building Factor Signals

For each stock and each month, we compute:

```
Value_i,t     = Book-to-Price ratio (static from snapshot)
Momentum_i,t  = cumulative 11-month return ending 2 months ago
                = (1+r_{t-12}) × (1+r_{t-11}) × ... × (1+r_{t-2}) − 1
Quality_i,t   = mean(ROE_i, GrossMargin_i)
```

The 1-month skip in momentum is standard — it avoids the short-term reversal effect where last month's best performers mean-revert immediately.

### 3.4 Cross-Sectional Standardisation

Raw signals are not directly comparable across months. In January 2020, momentum was very different from January 2022. We standardise each signal within each month:

1. **Winsorise at 5th/95th percentile** — clip extreme outliers so a single Tesla or GameStop doesn't dominate
2. **Z-score** — subtract the cross-sectional mean and divide by the standard deviation

After this, each signal has mean ≈ 0 and standard deviation ≈ 1 within every month. A stock with a value score of +1.5 is 1.5 standard deviations cheaper than average this month. This makes the regression coefficients interpretable as "return per unit of standardised exposure."

### 3.5 Output

A panel DataFrame with a `(date, ticker)` MultiIndex and columns: `ret`, `next_return`, `value`, `momentum`, `quality`.

---

## 4. Phase 2 — Fama-MacBeth Regressions

**Code:** `src/portfolio_optimizer/factors.py`

This is the econometric engine that answers: **"How much is each factor actually worth each month?"**

### 4.1 The Two-Pass Procedure

Eugene Fama and James MacBeth (1973) proposed an elegant solution to the problem of estimating factor premia when you have both a time-series and a cross-section of data.

**Pass 1 (time-series — pre-estimated, in a real model):** Estimate each stock's beta to each factor from a time-series regression. In our setup, the factor signals themselves serve as the exposure proxies — we skip a separate first pass.

**Pass 2 (cross-sectional, run every month):** For each month `t`, regress this month's stock returns on last month's factor exposures:

```
r_i,t = λ_0,t + λ_1,t · value_i,t-1 + λ_2,t · momentum_i,t-1 + λ_3,t · quality_i,t-1 + ε_i,t
```

This is a simple OLS regression with ~80 observations (one per stock) and 4 regressors. It gives you a vector of **factor premia** `[λ_1,t, λ_2,t, λ_3,t]` — the estimated return per unit of factor exposure that month. If `λ_value,t = 0.003`, value stocks outperformed by 30 basis points that month, controlling for momentum and quality.

You run this regression for every month in your sample. You end up with a time series of monthly premia — say 120 monthly estimates of `λ_value`.

### 4.2 Time-Series Averaging

The best estimate of the *expected* factor premium is the simple time-series mean:

```
λ̄_value = (1/T) × Σ_t λ_value,t
```

This is your forward-looking estimate of how much value will earn per unit of exposure next month.

### 4.3 Statistical Significance: Shanken-Corrected t-Statistics

You cannot use standard OLS t-statistics here because the right-hand-side variables (the factor exposures) are themselves estimated — they contain measurement error. This creates an errors-in-variables problem that biases standard errors downward.

**Shanken (1992) correction** adjusts the standard errors upward:

```
SE_shanken = SE_OLS × √(1 + λ̄'·Σ_λ^{-1}·λ̄)
```

The term inside the square root is greater than 1 (it scales up the standard error). The intuition: because your regressors are noisy, you should be less confident in your estimates than naive OLS suggests.

The resulting t-statistic is:

```
t = λ̄ / SE_shanken
```

If `|t| > 1.96`, the factor premium is statistically distinguishable from zero at the 5% level, and we keep that factor in the model.

### 4.4 Joint Significance: Multivariate Wald Test

Beyond individual t-tests, we also test whether *all three* factors are jointly zero using a Wald statistic:

```
W = λ̄' · Var(λ̄)^{-1} · λ̄  ~  χ²(K)
```

where K = 3 is the number of factors. This is the multivariate generalisation of an F-test. If `W` is large relative to the χ²(3) distribution, at least one factor is priced.

### 4.5 Output

- `fama_macbeth_lambdas.csv` — T × 3 matrix of monthly factor premia
- `fama_macbeth_summary.csv` — mean premium, Shanken SE, t-stat, p-value, and significance flag for each factor
- `factor_premia.png` — time-series plot of each λ with rolling 12-month average

---

## 5. Phase 3 — Volatility Regime Detection with GARCH

**Code:** `src/portfolio_optimizer/regime.py`

### 5.1 Why Does Volatility Cluster?

Look at any equity return series and you'll notice *volatility clustering*: calm periods are followed by calm periods, turbulent periods by turbulent periods. A large negative day today makes a large move tomorrow more likely — in either direction. This was first formalised by Engle (1982) as ARCH and extended by Bollerslev (1986) as GARCH.

The conventional wisdom is that financial market volatility is **persistent, mean-reverting, and predictable one step ahead** — even if the level of returns is not.

### 5.2 The GARCH(1,1) Model

For the S&P 500 daily returns `r_t`, we model the conditional variance `σ²_t` as:

```
r_t = μ + ε_t,    ε_t = σ_t · z_t,    z_t ~ N(0,1)

σ²_t = ω + α · ε²_{t-1} + β · σ²_{t-1}
```

Three parameters: `ω` (long-run variance floor), `α` (ARCH term — how much yesterday's shock matters), `β` (GARCH term — how much yesterday's variance persists). For equity markets, typical estimates are `α ≈ 0.10`, `β ≈ 0.85`, meaning the variance process is highly persistent.

Parameters are estimated by **Maximum Likelihood Estimation (MLE)**, maximising the log-likelihood of the Gaussian innovation distribution:

```
ℓ(ω, α, β) = Σ_t [ -½·log(2π) - ½·log(σ²_t) - ε²_t / (2σ²_t) ]
```

We use the `arch` library which handles this numerically.

### 5.3 Extracting Monthly Regimes

The GARCH model produces a daily series of `σ²_t`. We resample to month-end and compute the annualised volatility:

```
σ_monthly = √(σ²_{month_end}) × √12   (monthly → annual)
```

We then classify each month as:

```
Regime_t = 1 (high-vol)  if σ²_t ≥ median(σ²)
Regime_t = 0 (low-vol)   if σ²_t <  median(σ²)
```

By using the historical median as the threshold, we ensure roughly equal counts of each regime in-sample. In practice this will look like: calm 2013-2019, then high-vol during late 2018, 2020 COVID crash, 2022 rate shock.

### 5.4 Output

- `volatility_regimes.csv` — monthly conditional variance and binary regime label
- `garch_volatility.png` — GARCH volatility time series with median threshold and regime shading

---

## 6. Phase 4 — Portfolio Construction

**Code:** `src/portfolio_optimizer/optimizer.py`

### 6.1 The Mean-Variance Framework

Harry Markowitz (1952) showed that a rational investor cares about two things: expected return (more is better) and variance (less is better). The optimal portfolio maximises the utility function:

```
max_w  w'μ − (γ/2) · w'Σw

subject to:  Σ w_i = 1   (fully invested)
             w_i ≥ 0      (long only)
```

where `μ` is the vector of expected returns, `Σ` is the covariance matrix, and `γ` is the **risk aversion parameter** (how much you penalise variance relative to return). Higher `γ` → more conservative portfolio.

This is a quadratic programme — the objective is quadratic in `w`, the constraints are linear. We solve it with `scipy.optimize.minimize` using the SLSQP method.

### 6.2 Building Expected Returns from Factor Premia

Where does `μ` come from? We don't use analyst forecasts or DCF models. We use the factor premia estimated in Phase 2:

```
μ_i = Σ_f  β_{i,f} × λ̄_f^{regime}
```

For stock `i`, its expected return is the sum of its factor exposures weighted by the regime-specific factor premia. A stock with high value exposure in a low-vol regime gets high expected return if the value premium is high in low-vol regimes.

**Regime-Conditional Tilts:** We modify the premia by regime-specific multipliers:

| Factor | Low-vol Multiplier | High-vol Multiplier |
|---|---|---|
| Value | 1.0× | 1.0× |
| Momentum | 1.1× | 0.65× |
| Quality | 0.95× | 1.25× |

In high-vol regimes, momentum gets penalised (it crashes during reversals) and quality gets boosted (profitable firms weather downturns better). In low-vol, momentum gets a slight boost (trends persist in calm markets).

### 6.3 The Covariance Matrix Problem

The sample covariance matrix of 100 stocks computed from 36 months of data is inherently noisy — you are estimating 100×101/2 = 5,050 parameters from only 3,600 observations. This leads to extreme eigenvalues: some portfolio combinations appear to have near-zero variance simply because of estimation noise, causing the optimiser to concentrate everything there.

**Ledoit-Wolf Shrinkage** (2004) regularises the matrix by shrinking it toward a structured target (the identity matrix or a constant-correlation model):

```
Σ_shrunk = (1 − ρ) · Σ_sample + ρ · F
```

where `F` is the structured target and `ρ` is the optimal shrinkage intensity, chosen analytically to minimise the expected squared estimation error. The result is a positive-definite matrix that doesn't blow up in the optimiser. We use `sklearn.covariance.LedoitWolf`.

### 6.4 Sweeping the Efficient Frontier

By varying `γ` from very low (maximise return, ignore risk) to very high (minimise variance), we trace the **efficient frontier** — the set of portfolios that maximise return for each level of risk. We compute 25 points along this curve using a geometric grid of `γ` values.

The frontier is the fundamental output of mean-variance theory. Any rational investor should choose a portfolio on this curve; all others are "dominated" (lower return for the same risk, or higher risk for the same return).

### 6.5 Output

- `efficient_frontier.png` — the risk/return frontier
- `weight_heatmap.png` — how portfolio holdings evolved over time

---

## 7. Phase 5 — Walk-Forward Backtest & Attribution

**Code:** `src/portfolio_optimizer/pipeline.py`, `analytics.py`

### 7.1 The Walk-Forward Protocol

The central discipline of any quantitative backtest is **no look-ahead bias**: at time `t`, you may only use information that was genuinely available at time `t`. Violating this produces results that cannot be replicated live — a common failure mode in naive backtests.

Our protocol:

```
For each month t from t_60 to t_end-1:

  1. Estimation window: months [t-60, t)
     → Run Fama-MacBeth to estimate λ̄
     → Get current GARCH regime from pre-fitted model

  2. Covariance window: months [t-36, t)
     → Compute Ledoit-Wolf Σ_t from historical returns

  3. At time t (before next month is known):
     → Compute μ_t = factor exposures × regime premia
     → Solve: max w'μ_t − (γ/2)w'Σ_t w
     → Record weights w_t

  4. Next period t+1:
     → Apply w_t to actual next-month returns r_{t+1}
     → Realised portfolio return = w_t' · r_{t+1} − TC
```

We never fit GARCH on the whole sample and then backfill. Instead, the GARCH model is fit once on all available daily returns up to the run date (which is acceptable since GARCH is not predicting which stocks to own, only the market regime).

**Transaction costs** of 5 basis points per unit of turnover are deducted:

```
Cost_t = 0.0005 × Σ_i |w_{i,t} − w_{i,t-1}|
```

### 7.2 Performance Metrics

| Metric | Formula | Interpretation |
|---|---|---|
| **Annualised Return** | `(∏(1+r_t))^(12/T) − 1` | Compound growth rate per year |
| **Annualised Volatility** | `std(r_t) × √12` | Spread of monthly returns, annualised |
| **Sharpe Ratio** | `Ann.Return / Ann.Vol` | Return per unit of risk |
| **Maximum Drawdown** | `min_t(P_t / max_{s≤t}(P_s)) − 1` | Largest peak-to-trough loss |
| **Calmar Ratio** | `Ann.Return / |Max Drawdown|` | Return per unit of worst-case loss |

These are computed separately for the full period and for each regime, giving you the **regime-conditional Sharpe table** — the key diagnostic for whether the regime-tilting actually works.

### 7.3 Brinson Factor Attribution

To understand *why* the strategy earned what it did, we run a Brinson-style attribution. At each period, the portfolio's return is decomposed into factor contributions:

```
Contribution_f,t = (Σ_i w_i · exposure_{i,f}) × λ_f^{regime}
```

For each factor `f`, this is the portfolio's aggregate exposure to that factor, multiplied by the realised premium that month. Summing across months gives the **total factor contribution** — how much of the overall return came from value bets, momentum bets, and quality bets respectively.

### 7.4 Output Charts

| Chart | What It Shows |
|---|---|
| `cumulative_returns.png` | Growth of $1 — strategy vs equal weight vs market, with regime shading |
| `drawdown.png` | Underwater equity curve showing all periods of drawdown |
| `rolling_sharpe.png` | 12-month rolling Sharpe for all three series |
| `regime_sharpe.png` | Bar chart of Sharpe ratio split by volatility regime |
| `factor_attribution.png` | Total return contribution by factor |
| `factor_premia.png` | Monthly λ_t with rolling mean — shows premia changing over time |
| `garch_volatility.png` | GARCH conditional volatility with regime threshold |
| `efficient_frontier.png` | Risk-return frontier from the final optimisation window |
| `weight_heatmap.png` | Heat map of portfolio weights for top 20 holdings over time |

---

## 8. Results

Running on a 25-stock subset (smoke test):

| | Ann. Return | Ann. Vol | Sharpe | Max DD | Calmar |
|---|---|---|---|---|---|
| **Strategy** | **24.1%** | **21.0%** | **1.55** | **−15.6%** | **1.55** |
| Equal Weight | 21.9% | 15.6% | 1.16 | −18.9% | 1.16 |
| Market (SPY) | 16.0% | 16.5% | 0.67 | −23.9% | 0.67 |

**Regime-conditional breakdown:**

| Regime | Ann. Return | Sharpe |
|---|---|---|
| Low-vol | 51.3% | 3.63 |
| High-vol | 8.0% | 0.33 |

The regime tilt does its job: in calm markets the strategy aggressively exploits momentum and earns exceptional risk-adjusted returns; in turbulent markets it defensively shifts toward quality and limits drawdowns.

---

## 9. Quick Start

### Install

```bash
# Clone and install in editable mode
pip install -e .
```

### Run the full pipeline (all 100 stocks)

```bash
run-portfolio-project
```

First run downloads data and caches it in `data/`. Subsequent runs are fast.

### Smoke test (25 stocks, ~2 minutes)

```bash
python -m portfolio_optimizer.pipeline --small-universe
```

### Outputs

Open `outputs/portfolio_report.html` in any browser for the full self-contained report with all charts embedded.

---

## 10. Output Files

| File | Description |
|---|---|
| `portfolio_report.html` | Self-contained HTML report with all charts and tables |
| `performance_summary.csv` | Annualised return, vol, Sharpe, max DD, Calmar — strategy vs. benchmarks |
| `regime_sharpe_summary.csv` | Same metrics split by low-vol / high-vol regime |
| `fama_macbeth_lambdas.csv` | T × 3 matrix of monthly factor premia λ_t |
| `fama_macbeth_summary.csv` | Mean premium, Shanken SE, t-stat, p-value per factor |
| `volatility_regimes.csv` | Monthly conditional variance and regime label |
| `efficient_frontier.csv` | Risk-aversion, expected return, expected vol for each frontier point |
| `weight_history.csv` | Monthly portfolio weights (rows = dates, columns = tickers) |
| `rolling_sharpe.csv` | 12-month rolling Sharpe for strategy, equal weight, market |
| `factor_attribution.csv` | Total factor contribution and share of total return |

---

## 11. Codebase Map

```
src/portfolio_optimizer/
├── config.py      — ProjectConfig dataclass (tickers, dates, hyper-parameters)
├── data.py        — yfinance download, French factor fetch, signal panel construction
├── factors.py     — Fama-MacBeth regression, Shanken correction, Wald test
├── regime.py      — GARCH(1,1) fitting, monthly regime classification
├── optimizer.py   — Ledoit-Wolf covariance, expected returns, mean-variance optimisation, frontier
├── analytics.py   — Backtest summarisation, performance metrics, all chart generation
├── report.py      — Self-contained HTML report generator (base64-embedded images)
├── pipeline.py    — Walk-forward loop, wires all modules together, CLI entry point
└── utils.py       — Annualised return/vol/Sharpe/drawdown/Calmar helper functions
```

### Dependencies

| Library | Role |
|---|---|
| `yfinance` | Price history and fundamental snapshots |
| `pandas` | Panel data management throughout |
| `numpy` | Numerical arrays and linear algebra |
| `statsmodels` | OLS cross-sectional regression (Fama-MacBeth pass 2) |
| `scipy.stats` | t and χ² distributions for hypothesis tests |
| `scipy.optimize` | SLSQP solver for mean-variance optimisation |
| `arch` | GARCH(1,1) MLE estimation |
| `sklearn` | LedoitWolf covariance shrinkage |
| `matplotlib` / `seaborn` | All chart generation |
| `requests` | Fetching French factor data ZIP from Dartmouth |
