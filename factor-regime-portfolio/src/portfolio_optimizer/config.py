from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_TICKERS = [
    "AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "BRK-B", "JPM", "XOM", "UNH",
    "LLY", "V", "MA", "AVGO", "PG", "HD", "COST", "MRK", "ABBV", "PEP",
    "KO", "BAC", "WMT", "CVX", "ADBE", "CRM", "AMD", "TMO", "NFLX", "ACN",
    "MCD", "DHR", "CSCO", "WFC", "LIN", "ABT", "DIS", "INTU", "TXN", "CMCSA",
    "INTC", "AMGN", "QCOM", "VZ", "CAT", "GE", "IBM", "PM", "RTX", "SPGI",
    "BA", "NOW", "BKNG", "GS", "MS", "BLK", "SCHW", "ISRG", "AMAT", "HON",
    "PLD", "DE", "LOW", "UNP", "COP", "NEE", "MDT", "ADP", "SBUX", "TJX",
    "VRTX", "BMY", "PGR", "LMT", "GILD", "ADI", "CB", "MMC", "C", "SYK",
    "ELV", "MU", "TMUS", "MO", "SO", "CI", "DUK", "ZTS", "NKE", "CL",
    "EQIX", "APD", "AON", "TGT", "USB", "PNC", "REGN", "EOG", "FIS", "ITW"
]


@dataclass(slots=True)
class ProjectConfig:
    project_root: Path
    data_dir: Path = field(init=False)
    output_dir: Path = field(init=False)
    tickers: list[str] = field(default_factory=lambda: DEFAULT_TICKERS.copy())
    market_symbol: str = "SPY"
    start_date: str = "2014-01-01"
    end_date: str | None = None
    estimation_window: int = 60
    covariance_window: int = 36
    min_cross_section: int = 25
    risk_aversion: float = 4.0
    frontier_points: int = 25
    rolling_sharpe_window: int = 12
    transaction_cost_bps: float = 5.0
    high_vol_percentile: float = 0.5
    high_vol_tilt: dict[str, float] = field(
        default_factory=lambda: {"value": 1.0, "momentum": 0.65, "quality": 1.25}
    )
    low_vol_tilt: dict[str, float] = field(
        default_factory=lambda: {"value": 1.0, "momentum": 1.1, "quality": 0.95}
    )
    signal_floor: float = -3.0
    signal_cap: float = 3.0
    small_universe_mode: bool = False

    def __post_init__(self) -> None:
        self.data_dir = self.project_root / "data"
        self.output_dir = self.project_root / "outputs"

    @classmethod
    def from_root(cls, project_root: str | Path) -> "ProjectConfig":
        return cls(project_root=Path(project_root))
