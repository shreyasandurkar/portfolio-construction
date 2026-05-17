"""Generate a self-contained HTML report from pipeline outputs."""
from __future__ import annotations

import base64
import textwrap
from pathlib import Path

import pandas as pd

# ── Public entry point ───────────────────────────────────────────────────────

def generate_report(
    output_dir: Path,
    performance_summary: pd.DataFrame,
    regime_summary: pd.DataFrame,
    factor_attribution: pd.DataFrame,
    lambda_summary: pd.DataFrame,
) -> Path:
    """Build an HTML report and write it to *output_dir/portfolio_report.html*."""
    html = _build_html(output_dir, performance_summary, regime_summary, factor_attribution, lambda_summary)
    report_path = output_dir / "portfolio_report.html"
    report_path.write_text(html, encoding="utf-8")
    return report_path


# ── HTML builder ─────────────────────────────────────────────────────────────

def _build_html(
    output_dir: Path,
    performance_summary: pd.DataFrame,
    regime_summary: pd.DataFrame,
    factor_attribution: pd.DataFrame,
    lambda_summary: pd.DataFrame,
) -> str:
    def img(name: str, alt: str = "") -> str:
        p = output_dir / name
        if not p.exists():
            return f'<p class="missing">[Chart not found: {name}]</p>'
        data = base64.b64encode(p.read_bytes()).decode()
        return f'<img src="data:image/png;base64,{data}" alt="{alt}" class="chart">'

    perf_html = _df_to_html(_fmt_perf(performance_summary), "Performance Summary")
    regime_html = _df_to_html(_fmt_perf(regime_summary), "Regime-Conditional Performance")
    factor_html = _df_to_html(factor_attribution.map(lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)), "Factor Attribution")
    lambda_html = _df_to_html(lambda_summary.map(lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)), "Fama-MacBeth Factor Premia")

    body = textwrap.dedent(f"""
    <header>
      <h1>Factor-Regime Portfolio – Research Report</h1>
      <p class="subtitle">Walk-forward backtest with GARCH regime detection, Fama-MacBeth factor premia, and Ledoit-Wolf mean-variance optimisation</p>
    </header>

    <nav>
      <a href="#overview">Overview</a>
      <a href="#phase1">Data &amp; Signals</a>
      <a href="#phase2">Fama-MacBeth</a>
      <a href="#phase3">Regime Detection</a>
      <a href="#phase4">Optimisation</a>
      <a href="#phase5">Backtest</a>
    </nav>

    <!-- ══ OVERVIEW ═══════════════════════════════════════════════════════ -->
    <section id="overview">
      <h2>Executive Overview</h2>
      <div class="card-row">
        {_kpi_cards(performance_summary)}
      </div>
      {perf_html}
    </section>

    <!-- ══ PHASE 1 – DATA & SIGNALS ══════════════════════════════════════ -->
    <section id="phase1">
      <h2>Phase 1 – Data &amp; Factor Signals</h2>
      <p>
        Monthly closing prices for ~100 S&amp;P 500 constituents are downloaded via <strong>yfinance</strong>
        (10-year window). Three cross-sectional factor signals are computed each month:
      </p>
      <ul>
        <li><strong>Value</strong> – Book-to-Price ratio from fundamental snapshot</li>
        <li><strong>Momentum</strong> – 12-month cumulative return, skipping the last month</li>
        <li><strong>Quality</strong> – Average of Return on Equity and Gross Profit Margin</li>
      </ul>
      <p>
        Each signal is winsorised at the 5th/95th cross-sectional percentile and
        z-scored to zero mean and unit variance within each month.
      </p>
    </section>

    <!-- ══ PHASE 2 – FAMA-MACBETH ════════════════════════════════════════ -->
    <section id="phase2">
      <h2>Phase 2 – Fama-MacBeth Regressions</h2>
      <p>
        Each month, stock returns are regressed cross-sectionally on the three lagged factor
        exposures to estimate the <em>realised factor premium</em> λ<sub>t</sub>.
        Shanken-corrected t-statistics determine statistical significance.
        The multivariate Wald test assesses joint significance of all premia.
      </p>
      {lambda_html}
      <div class="chart-grid">
        {img("factor_premia.png", "Factor premia evolution")}
      </div>
    </section>

    <!-- ══ PHASE 3 – REGIME DETECTION ════════════════════════════════════ -->
    <section id="phase3">
      <h2>Phase 3 – Volatility Regime Detection</h2>
      <p>
        A <strong>GARCH(1,1)</strong> model is fitted to daily S&amp;P 500 (SPY) returns using
        maximum-likelihood estimation. The end-of-month conditional variance σ²<sub>t</sub>
        is thresholded at its historical median to produce a binary regime label
        R<sub>t</sub> ∈ {"{0 (low-vol), 1 (high-vol)}"}.
      </p>
      <div class="chart-grid">
        {img("garch_volatility.png", "GARCH conditional volatility")}
      </div>
      {regime_html}
      <div class="chart-grid">
        {img("regime_sharpe.png", "Regime-conditional Sharpe")}
      </div>
    </section>

    <!-- ══ PHASE 4 – OPTIMISATION ═════════════════════════════════════════ -->
    <section id="phase4">
      <h2>Phase 4 – Portfolio Construction</h2>
      <p>
        A rolling 36-month <strong>Ledoit-Wolf shrinkage</strong> covariance matrix regularises
        the sample covariance. Expected returns are computed as
        μ<sub>i</sub> = Σ<sub>f</sub> β<sub>if</sub> × λ̄<sub>f</sub><sup>regime</sup>,
        where regime-specific premia apply <em>factor tilts</em>:
        momentum is down-weighted and quality up-weighted in high-vol regimes.
        The long-only mean-variance problem is solved with <em>scipy.optimize</em>
        sweeping the risk-aversion parameter γ to trace the efficient frontier.
      </p>
      <div class="chart-grid two-col">
        {img("efficient_frontier.png", "Efficient frontier")}
        {img("weight_heatmap.png", "Weight heatmap")}
      </div>
    </section>

    <!-- ══ PHASE 5 – BACKTEST ═════════════════════════════════════════════ -->
    <section id="phase5">
      <h2>Phase 5 – Walk-Forward Backtest &amp; Attribution</h2>
      <p>
        Every month the entire pipeline (Fama-MacBeth, GARCH regime, covariance,
        mean-variance optimisation) is re-estimated using only data available up to
        date <em>t</em>. Weights are applied to the <em>next</em> month's returns.
        Transaction costs of 5 bps per unit of turnover are deducted.
      </p>
      <div class="chart-grid">
        {img("cumulative_returns.png", "Cumulative returns")}
      </div>
      <div class="chart-grid">
        {img("drawdown.png", "Drawdown")}
      </div>
      <div class="chart-grid">
        {img("rolling_sharpe.png", "Rolling Sharpe")}
      </div>
      <div class="chart-grid">
        {img("factor_attribution.png", "Factor attribution")}
      </div>
      {factor_html}
    </section>
    """)

    return _html_document("Factor-Regime Portfolio Report", body)


# ── Helpers ──────────────────────────────────────────────────────────────────

_PCT_FMT = "{:.2%}"


def _fmt_perf(df: pd.DataFrame) -> pd.DataFrame:
    """Format a performance summary DataFrame with mixed % and float columns."""
    pct_cols = [c for c in ["annual_return", "annual_volatility", "max_drawdown"] if c in df.columns]
    float_cols = [c for c in ["sharpe", "calmar"] if c in df.columns]
    result = df.copy().astype(object)
    for c in pct_cols:
        result[c] = df[c].apply(lambda v: f"{v:.2%}" if pd.notna(v) else "—")
    for c in float_cols:
        result[c] = df[c].apply(lambda v: f"{v:.3f}" if pd.notna(v) else "—")
    return result


def _df_to_html(df: pd.DataFrame, title: str) -> str:
    raw = df.to_html(classes="data-table", border=0, escape=False)
    return f'<div class="table-wrap"><h3>{title}</h3>{raw}</div>'


def _kpi_cards(perf: pd.DataFrame) -> str:
    cards = []
    strategy = perf.loc["strategy"] if "strategy" in perf.index else perf.iloc[0]
    kpis = [
        ("Annualised Return", f"{strategy.get('annual_return', float('nan')):.2%}"),
        ("Annualised Vol", f"{strategy.get('annual_volatility', float('nan')):.2%}"),
        ("Sharpe Ratio", f"{strategy.get('sharpe', float('nan')):.3f}"),
        ("Max Drawdown", f"{strategy.get('max_drawdown', float('nan')):.2%}"),
        ("Calmar Ratio", f"{strategy.get('calmar', float('nan')):.3f}"),
    ]
    for label, val in kpis:
        cards.append(f'<div class="kpi-card"><div class="kpi-val">{val}</div><div class="kpi-lbl">{label}</div></div>')
    return "\n".join(cards)


def _html_document(title: str, body: str) -> str:
    css = textwrap.dedent("""
        *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: 'Segoe UI', Arial, sans-serif; background: #f4f6f9; color: #222; }
        header {
            background: linear-gradient(135deg, #1a237e 0%, #283593 60%, #3949ab 100%);
            color: white; padding: 2.5rem 3rem 2rem;
        }
        header h1 { font-size: 1.9rem; font-weight: 700; letter-spacing: -0.3px; }
        header .subtitle { margin-top: .6rem; opacity: .85; font-size: .95rem; max-width: 70ch; }
        nav {
            background: #283593; display: flex; gap: 0; overflow-x: auto;
            position: sticky; top: 0; z-index: 100; box-shadow: 0 2px 6px rgba(0,0,0,.25);
        }
        nav a {
            color: rgba(255,255,255,.85); padding: .7rem 1.4rem; text-decoration: none;
            font-size: .88rem; font-weight: 500; transition: background .2s;
            white-space: nowrap; border-right: 1px solid rgba(255,255,255,.1);
        }
        nav a:hover { background: rgba(255,255,255,.12); color: white; }
        section {
            max-width: 1200px; margin: 2.5rem auto; padding: 0 2rem;
        }
        section h2 {
            font-size: 1.35rem; color: #1a237e; margin-bottom: 1.1rem;
            padding-bottom: .45rem; border-bottom: 2px solid #3949ab;
        }
        section h3 { font-size: 1rem; color: #37474f; margin: 1.2rem 0 .6rem; }
        section p, section li { line-height: 1.7; font-size: .92rem; color: #444; margin-bottom: .5rem; }
        section ul { padding-left: 1.4rem; }

        .card-row { display: flex; flex-wrap: wrap; gap: 1rem; margin-bottom: 1.5rem; }
        .kpi-card {
            background: white; border-radius: 10px; padding: 1.2rem 1.6rem;
            box-shadow: 0 1px 4px rgba(0,0,0,.12); min-width: 140px; flex: 1;
            text-align: center;
        }
        .kpi-val { font-size: 1.5rem; font-weight: 700; color: #1a237e; }
        .kpi-lbl { font-size: .78rem; color: #78909c; margin-top: .3rem; text-transform: uppercase; letter-spacing: .05em; }

        .chart { width: 100%; border-radius: 8px; box-shadow: 0 1px 6px rgba(0,0,0,.13); display: block; }
        .chart-grid { margin: 1.2rem 0; }
        .chart-grid.two-col { display: grid; grid-template-columns: 1fr 1fr; gap: 1.2rem; }
        @media(max-width:700px){ .chart-grid.two-col { grid-template-columns: 1fr; } }

        .table-wrap { background: white; border-radius: 10px; padding: 1.2rem 1.4rem; margin: 1.2rem 0; box-shadow: 0 1px 4px rgba(0,0,0,.1); overflow-x: auto; }
        .data-table { width: 100%; border-collapse: collapse; font-size: .86rem; }
        .data-table th { background: #e8eaf6; color: #283593; padding: .55rem .9rem; text-align: right; font-weight: 600; white-space: nowrap; }
        .data-table th:first-child { text-align: left; }
        .data-table td { padding: .5rem .9rem; text-align: right; border-bottom: 1px solid #eceff1; color: #333; }
        .data-table td:first-child { text-align: left; font-weight: 500; }
        .data-table tr:hover td { background: #f5f5f5; }
        .missing { color: #b71c1c; font-size: .85rem; font-style: italic; }
    """)

    return textwrap.dedent(f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="UTF-8">
      <meta name="viewport" content="width=device-width, initial-scale=1">
      <title>{title}</title>
      <style>{css}</style>
    </head>
    <body>
    {body}
    </body>
    </html>
    """)
