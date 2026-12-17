"""Market data of one stock, ready for the structured product engines.

Yahoo option quotes -> clean smiles -> SSVI surface. Everything is then scaled so
that today's spot is 1, the convention of ``autocallable_models``.

Yahoo quotes are often empty or stale when the US market is closed. A download is
therefore saved only when it can be calibrated, and the last good snapshot is
used when a new one cannot.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

import quant_research
from quant_research.data.providers.yfinance_options import (
    download_option_chain, load_option_snapshot, save_snapshot,
)
from quant_research.models.volatility.implied import build_smiles, thin_smiles
from quant_research.models.volatility.local_vol import SSVISurface, calibrate_ssvi

DATA = Path(quant_research.__file__).resolve().parents[2] / "00_Data" / "raw"

# Large US capitalizations, December 2026. A fixed list: the ranking moves slowly.
US_LARGE_CAPS = {
    "AAPL": "Apple", "GOOGL": "Alphabet", "MSFT": "Microsoft", "NVDA": "Nvidia", "AMZN": "Amazon",
    "META": "Meta", "AVGO": "Broadcom", "TSLA": "Tesla", "BRK-B": "Berkshire Hathaway", "LLY": "Eli Lilly",
}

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

    @property
    def last_maturity(self):
        """Longest quoted maturity; the surface is extrapolated beyond it."""
        return float(self.surface.maturities[-1])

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
                       spot, float(chain["rate"].iloc[0]), surface, rmse)


def load_stock(ticker: str, refresh: bool = False, folder: Path = DATA) -> StockMarket:
    """Today's snapshot if there is one, otherwise a download, otherwise the last good snapshot."""
    snapshots = sorted(Path(folder).glob(f"{ticker}_options_*.csv"), reverse=True)
    today = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")
    if not refresh and snapshots and snapshots[0].stem.endswith(today):
        try:
            return calibrate_stock(load_option_snapshot(snapshots[0]))
        except ValueError:
            pass
    try:
        chain = download_option_chain(ticker, max_expiries=14, min_days=14, max_days=1000)
        market = calibrate_stock(chain)
    except Exception as exc:  # network or quote problem: an older snapshot is still useful
        for path in snapshots:
            try:
                market = calibrate_stock(load_option_snapshot(path))
            except ValueError:
                continue
            return replace(market, warning=f"Yahoo quotes not usable now ({exc}): older snapshot used.")
        raise ValueError(f"No usable option quotes for {ticker}: {exc}. Yahoo quotes are reliable while the US "
                         "market is open (15:30-22:00 Paris time).") from exc
    save_snapshot(chain, Path(folder) / f"{ticker}_options_{chain['quote_time'].iloc[0][:10]}.csv")
    return market
