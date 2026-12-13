"""Option chains from Yahoo Finance, with CSV snapshots for reproducibility."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

COLUMNS = ["quote_time", "ticker", "spot", "rate", "expiry", "maturity", "option_type",
           "strike", "bid", "ask", "last", "volume", "open_interest"]


def download_option_chain(ticker: str, max_expiries: int = 12, min_days: int = 7,
                          max_days: int = 800) -> pd.DataFrame:
    """Download calls and puts for expiries spread evenly in log-maturity.

    Maturities are measured from the time of the last underlying quote, not from
    now, so that a chain downloaded during the week-end is not aged by two days.
    ``rate`` is the 13-week T-bill yield (^IRX), converted to a continuously
    compounded rate and used for every maturity.

    Yahoo quotes are delayed and often empty (bid = 0) outside market hours.
    """
    if not ticker or not ticker.strip():
        raise ValueError("Ticker cannot be empty.")
    ticker = ticker.strip().upper()
    source = yf.Ticker(ticker)
    expiries = pd.DatetimeIndex(source.options)
    if len(expiries) == 0:
        raise ValueError(f"No listed options found for ticker '{ticker}'.")

    underlying = source.option_chain(str(expiries[0].date())).underlying
    spot = float(underlying["regularMarketPrice"])
    quote_time = pd.Timestamp(underlying["regularMarketTime"], unit="s", tz="UTC").tz_convert("America/New_York")
    bill = yf.Ticker("^IRX").history(period="1mo")["Close"].dropna()
    if bill.empty:
        raise ValueError("The ^IRX rate is not available.")
    rate = float(np.log1p(bill.iloc[-1] / 100.0 * 0.25) / 0.25)

    closes = expiries.tz_localize("America/New_York") + pd.Timedelta(hours=16)
    days = (closes - quote_time) / pd.Timedelta(days=1)
    usable = np.flatnonzero((days >= min_days) & (days <= max_days))
    if usable.size == 0:
        raise ValueError(f"No expiry between {min_days} and {max_days} days for '{ticker}'.")
    log_days = np.log(days[usable])
    targets = np.linspace(log_days.min(), log_days.max(), min(max_expiries, usable.size))
    chosen = np.unique([usable[np.abs(log_days - target).argmin()] for target in targets])

    frames = []
    for i in chosen:
        chain = source.option_chain(str(expiries[i].date()))
        for option_type, side in (("call", chain.calls), ("put", chain.puts)):
            frames.append(pd.DataFrame({
                "quote_time": quote_time.isoformat(), "ticker": ticker, "spot": spot, "rate": rate,
                "expiry": str(expiries[i].date()), "maturity": days[i] / 365.0,
                "option_type": option_type, "strike": side["strike"],
                "bid": side["bid"].fillna(0.0), "ask": side["ask"].fillna(0.0), "last": side["lastPrice"],
                "volume": side["volume"].fillna(0.0), "open_interest": side["openInterest"].fillna(0.0),
            }))
    return pd.concat(frames, ignore_index=True)[COLUMNS]


def save_snapshot(data: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    return path


def load_option_snapshot(path: str | Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    missing = set(COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return data
