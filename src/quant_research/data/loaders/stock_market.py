"""Market data of one stock, ready for the structured product engines.

Yahoo option quotes -> clean smiles -> SSVI surface. Everything is then scaled so
that today's spot is 1, the convention of ``autocallable_models``.

Yahoo quotes are often empty or stale when the US market is closed. A download is
therefore saved only when it can be calibrated, and the last good snapshot is
used when a new one cannot.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import quant_research
from quant_research.data.providers.yfinance import download_history
from quant_research.data.providers.yfinance_options import (
    download_option_chain, load_option_snapshot, save_snapshot,
)
from quant_research.models.volatility.fourier import MODELS, calibrate
from quant_research.models.volatility.implied import build_smiles, thin_smiles
from quant_research.models.volatility.local_vol import SSVISurface, calibrate_ssvi
from quant_research.models.volatility.lsv import calibrate_lsv
from quant_research.pricing.basket_models import Asset

DATA = Path(quant_research.__file__).resolve().parents[2] / "00_Data" / "raw"

# Large US capitalizations, December 2026. A fixed list: the ranking moves slowly.
US_LARGE_CAPS = {
    "AAPL": "Apple", "GOOGL": "Alphabet", "MSFT": "Microsoft", "NVDA": "Nvidia", "AMZN": "Amazon",
    "META": "Meta", "AVGO": "Broadcom", "TSLA": "Tesla", "BRK-B": "Berkshire Hathaway", "LLY": "Eli Lilly",
}

# Every model that can be simulated. SABR is absent: it describes one maturity at a
# time, not a path. GARCH too: it is fitted on past returns, not on option prices.
PRICING_MODELS = ("Black-Scholes", "Local volatility", "Merton", "Heston", "Bates", "LSV")

MIN_EXPIRIES, MIN_LAST_MATURITY, MAX_RMSE = 3, 0.75, 0.03


@dataclass(frozen=True, eq=False)
class StockMarket:
    """``surface`` is in dollars, as calibrated; ``for_note`` rescales it."""

    ticker: str
    quote_time: pd.Timestamp
    spot: float
    rate: float
    surface: SSVISurface
    rmse: float
    warning: str = ""
    quotes: pd.DataFrame | None = None
    models: dict = field(default_factory=dict)  # calibrated on demand

    @property
    def last_maturity(self):
        """Longest quoted maturity; the surface is extrapolated beyond it."""
        return float(self.surface.maturities[-1])

    def model(self, name):
        """Merton, Heston or Bates calibrated on all the quotes, once."""
        if name not in self.models:
            if self.quotes is None:
                raise ValueError("option quotes are required to calibrate a model.")
            self.models[name] = calibrate(MODELS[name], self.quotes)
        return self.models[name]

    def asset(self, maturity, model="Local volatility", rate=None, mixing=0.5):
        """``Asset`` for ``basket_models`` under one of ``PRICING_MODELS``.

        All of them share the same forward; Black-Scholes uses the at-the-money
        volatility of ``maturity``. ``mixing`` only concerns the LSV model.
        """
        if model not in PRICING_MODELS:
            raise ValueError(f"model must be one of {PRICING_MODELS}.")
        inputs = self.for_note(maturity)
        carry = inputs["risk_free_rate"] - inputs["dividend_yield"]
        base = Asset(inputs["volatility"], (self.rate if rate is None else rate) - carry)
        if model == "Black-Scholes":
            return base
        if model == "Local volatility":
            return replace(base, surface=inputs["surface"])
        if model == "LSV":
            key = ("LSV", maturity, mixing)
            if key not in self.models:
                self.models[key] = calibrate_lsv(inputs["surface"], self.model("Heston"), maturity, mixing)
            return replace(base, model=self.models[key])
        return replace(base, model=self.model(model))

    def for_note(self, maturity):
        """Keyword arguments of ``note_pde`` and ``note_mc`` for this maturity.

        The engines use one constant carry. The dividend yield is the one that
        gives the forward implied by the options at ``maturity``, and the surface
        is placed on the same forward curve so that both stay consistent.
        """
        carry = float(np.log(self.surface.forward(maturity) / self.spot)) / maturity
        surface = replace(self.surface, spot=1.0, forwards=np.exp(carry * self.surface.maturities))
        return {"risk_free_rate": self.rate, "dividend_yield": self.rate - carry,
                "volatility": float(surface.implied_vol_k(0.0, maturity)), "surface": surface}


def calibrate_stock(chain: pd.DataFrame) -> StockMarket:
    """Raise ValueError when the quotes are too poor to price a note."""
    quotes = thin_smiles(build_smiles(chain))
    if quotes["maturity"].nunique() < MIN_EXPIRIES or quotes["maturity"].max() < MIN_LAST_MATURITY:
        raise ValueError("too few maturities with usable option quotes")
    spot = float(chain["spot"].iloc[0])
    surface = calibrate_ssvi(quotes, spot)
    errors = np.concatenate([surface.implied_vol_k(group["k"], maturity) - group["iv"]
                             for maturity, group in quotes.groupby("maturity")])
    rmse = float(np.sqrt(np.mean(errors**2)))
    if rmse > MAX_RMSE:
        raise ValueError(f"the volatility surface does not fit the quotes (error {100 * rmse:.1f} points)")
    return StockMarket(str(chain["ticker"].iloc[0]), pd.Timestamp(chain["quote_time"].iloc[0]),
                       spot, float(chain["rate"].iloc[0]), surface, rmse, quotes=quotes)


def latest_quotes(ticker: str, analyse, refresh: bool = False, folder: Path = DATA, **download):
    """``(analyse(chain), warning)`` for the most recent usable option quotes.

    Today's snapshot if there is one, otherwise a download, otherwise the last
    snapshot that ``analyse`` accepts. A download is saved only if it is usable.
    """
    name = ticker.replace("^", "")
    snapshots = sorted(Path(folder).glob(f"{name}_options_*.csv"), reverse=True)
    today = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
    if not refresh and snapshots and snapshots[0].stem.endswith(today):
        try:
            return analyse(load_option_snapshot(snapshots[0])), ""
        except ValueError:
            pass
    try:
        chain = download_option_chain(ticker, **download)
        result = analyse(chain)
    except Exception as exc:  # network or quote problem: an older snapshot is still useful
        for path in snapshots:
            try:
                return analyse(load_option_snapshot(path)), f"Yahoo quotes not usable now ({exc}): older snapshot used."
            except ValueError:
                continue
        raise ValueError(f"No usable option quotes for {ticker}: {exc}. Yahoo quotes are reliable while the US "
                         "market is open (15:30-22:00 Paris time).") from exc
    save_snapshot(chain, Path(folder) / f"{name}_options_{chain['quote_time'].iloc[0][:10]}.csv")
    return result, ""


def load_stock(ticker: str, refresh: bool = False, folder: Path = DATA) -> StockMarket:
    """One stock calibrated on its most recent usable quotes."""
    market, warning = latest_quotes(ticker, calibrate_stock, refresh, folder,
                                    max_expiries=14, min_days=14, max_days=1000)
    return replace(market, warning=warning)


def price_history(ticker: str, allow_download: bool, folder: Path = DATA) -> pd.Series | None:
    """Daily closes, from the local file or from Yahoo."""
    path = Path(folder) / f"{ticker.replace('^', '')}_daily.csv"
    if allow_download:
        # Yahoo's end date is exclusive.
        history = download_history(ticker, date.today() - timedelta(days=3650), date.today() + timedelta(days=1))
        history.index = history.index.tz_localize(None)
        save_snapshot(history.reset_index(), path)
    if not path.exists():
        return None
    return pd.read_csv(path, index_col=0, parse_dates=True)["Close"].dropna()


def recent_closes(ticker: str, folder: Path = DATA) -> pd.Series:
    """Daily closes downloaded now; the local file when Yahoo cannot be reached."""
    try:
        closes = price_history(ticker, True, folder)
    except Exception:  # offline: yesterday's file is enough for statistics on years
        closes = price_history(ticker, False, folder)
    if closes is None:
        raise ValueError(f"No price history for {ticker}.")
    return closes


def load_closes(tickers, years: int = 1, folder: Path = DATA) -> pd.DataFrame:
    """Daily closes of several stocks on their common dates, one column each."""
    closes = pd.DataFrame({ticker: recent_closes(ticker, folder) for ticker in tickers}).dropna()
    closes = closes[closes.index > closes.index[-1] - pd.DateOffset(years=years)]
    if len(closes) < 60:
        raise ValueError("The price histories have too few dates in common.")
    return closes


def historical_correlation(closes: pd.DataFrame) -> np.ndarray:
    """Correlation of daily log-returns."""
    return np.log(closes).diff().dropna().corr().to_numpy()


def basket_assets(stocks, maturity, model="Local volatility", mixing=0.5):
    """Common rate and one ``Asset`` per stock, for ``basket_models``.

    Snapshots may have been taken on different days. The first rate is used for
    all of them and each dividend yield is adjusted to keep its own forward.
    """
    rate = stocks[0].rate
    return rate, [stock.asset(maturity, model, rate, mixing) for stock in stocks]
