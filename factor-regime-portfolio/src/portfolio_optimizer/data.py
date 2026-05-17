from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from io import BytesIO, StringIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from .config import ProjectConfig
from .utils import month_end_index


@dataclass(slots=True)
class MarketDataBundle:
    monthly_returns: pd.DataFrame
    signals: pd.DataFrame
    ff_factors: pd.DataFrame
    market_returns: pd.Series


def extract_close_prices(history: pd.DataFrame, ticker: str | None = None) -> pd.DataFrame | pd.Series:
    if isinstance(history.columns, pd.MultiIndex):
        if "Close" in history.columns.get_level_values(0):
            close = history.xs("Close", axis=1, level=0)
        elif "Close" in history.columns.get_level_values(1):
            close = history.xs("Close", axis=1, level=1)
        else:
            raise ValueError("Downloaded price history does not include a Close column.")
        if ticker and ticker in close.columns:
            return close[ticker].rename(ticker)
        return close
    if "Close" not in history.columns:
        raise ValueError("Downloaded price history does not include a Close column.")
    close = history["Close"]
    if isinstance(close, pd.DataFrame):
        if ticker and ticker in close.columns:
            return close[ticker].rename(ticker)
        if close.shape[1] == 1:
            return close.iloc[:, 0].rename(ticker or close.columns[0])
    return close.rename(ticker) if ticker and isinstance(close, pd.Series) else close


def download_price_history(tickers: list[str], start_date: str, end_date: str | None) -> pd.DataFrame:
    history = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        group_by="ticker",
        actions=False,
        threads=True,
    )
    if history.empty:
        raise ValueError("No price history downloaded from yfinance.")
    close = extract_close_prices(history)
    close.index = month_end_index(close.index)
    monthly_close = close.resample("ME").last().dropna(how="all")
    monthly_returns = monthly_close.pct_change().dropna(how="all")
    return monthly_returns


def download_market_returns(symbol: str, start_date: str, end_date: str | None) -> tuple[pd.Series, pd.Series]:
    daily = yf.download(symbol, start=start_date, end=end_date, auto_adjust=True, progress=False, actions=False)
    close = extract_close_prices(daily, ticker=symbol)
    daily_returns = close.pct_change().dropna()
    monthly_returns = close.resample("ME").last().pct_change().dropna()
    monthly_returns.index = month_end_index(monthly_returns.index)
    return daily_returns, monthly_returns


def download_fama_french_factors(start_date: str) -> pd.DataFrame:
    url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip"
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    with ZipFile(BytesIO(response.content)) as zipped:
        member = zipped.namelist()[0]
        raw_text = zipped.read(member).decode("latin-1")

    lines = raw_text.splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith(",Mkt-RF"))
    end = next(index for index, line in enumerate(lines[start + 1 :], start + 1) if not line or not line[:6].isdigit())
    csv_text = "\n".join(lines[start:end])
    factors = pd.read_csv(StringIO(csv_text), index_col=0)
    factors.index = pd.PeriodIndex(factors.index.astype(str), freq="M").to_timestamp("M")
    factors = factors.div(100.0)
    factors.index.name = "date"
    return factors.loc[factors.index >= pd.Timestamp(start_date)].rename(columns=lambda col: col.strip())


def fetch_fundamental_snapshot(tickers: list[str]) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for ticker in tickers:
        info = yf.Ticker(ticker).info
        price_to_book = info.get("priceToBook")
        return_on_equity = info.get("returnOnEquity")
        gross_margins = info.get("grossMargins")
        rows.append(
            {
                "ticker": ticker,
                "book_to_price": np.nan if not price_to_book or price_to_book <= 0 else 1.0 / price_to_book,
                "roe": return_on_equity if return_on_equity is not None else np.nan,
                "gross_margin": gross_margins if gross_margins is not None else np.nan,
            }
        )
    fundamentals = pd.DataFrame(rows).set_index("ticker")
    fundamentals["quality"] = fundamentals[["roe", "gross_margin"]].mean(axis=1)
    return fundamentals[["book_to_price", "quality"]]


def build_signal_panel(
    monthly_returns: pd.DataFrame,
    fundamentals: pd.DataFrame,
    signal_floor: float,
    signal_cap: float,
) -> pd.DataFrame:
    momentum = (1.0 + monthly_returns).rolling(12).apply(np.prod, raw=True).shift(1) - 1.0
    value_map = fundamentals["book_to_price"].to_dict()
    quality_map = fundamentals["quality"].to_dict()

    stacked = monthly_returns.stack(future_stack=True).rename("ret").to_frame()
    stacked.index.names = ["date", "ticker"]
    stacked["momentum"] = momentum.stack(future_stack=True)
    stacked["value"] = stacked.index.get_level_values("ticker").map(value_map)
    stacked["quality"] = stacked.index.get_level_values("ticker").map(quality_map)

    def _standardize(frame: pd.DataFrame) -> pd.DataFrame:
        for column in ["value", "momentum", "quality"]:
            series = frame[column]
            lo = series.quantile(0.05)
            hi = series.quantile(0.95)
            series = series.clip(lo, hi)
            std = series.std(ddof=0)
            frame[column] = 0.0 if pd.isna(std) or np.isclose(std, 0.0) else (series - series.mean()) / std
            frame[column] = frame[column].clip(signal_floor, signal_cap)
        return frame

    signals = stacked.groupby(level="date", group_keys=False).apply(_standardize)
    signals["next_return"] = signals.groupby(level="ticker")["ret"].shift(-1)
    return signals.dropna(subset=["value", "momentum", "quality"], how="all")


def load_or_download_market_data(config: ProjectConfig) -> MarketDataBundle:
    price_cache = config.data_dir / "monthly_returns.csv"
    signal_cache = config.data_dir / "signals.csv"
    ff_cache = config.data_dir / "ff_factors.csv"
    market_cache = config.data_dir / "market_monthly_returns.csv"

    if all(path.exists() for path in [price_cache, signal_cache, ff_cache, market_cache]):
        monthly_returns = pd.read_csv(price_cache, index_col=0, parse_dates=True)
        signals = pd.read_csv(signal_cache, index_col=[0, 1], parse_dates=[0])
        ff_factors = pd.read_csv(ff_cache, index_col=0, parse_dates=True)
        market_returns = pd.read_csv(market_cache, index_col=0, parse_dates=True).iloc[:, 0]
        signals.index.names = ["date", "ticker"]
        return MarketDataBundle(monthly_returns, signals, ff_factors, market_returns)

    monthly_returns = download_price_history(config.tickers, config.start_date, config.end_date)
    _, market_returns = download_market_returns(config.market_symbol, config.start_date, config.end_date)
    ff_factors = download_fama_french_factors(config.start_date)
    fundamentals = fetch_fundamental_snapshot(monthly_returns.columns.tolist())
    signals = build_signal_panel(monthly_returns, fundamentals, config.signal_floor, config.signal_cap)

    monthly_returns.to_csv(price_cache)
    signals.to_csv(signal_cache)
    ff_factors.to_csv(ff_cache)
    market_returns.to_csv(market_cache)
    return MarketDataBundle(monthly_returns, signals, ff_factors, market_returns)
