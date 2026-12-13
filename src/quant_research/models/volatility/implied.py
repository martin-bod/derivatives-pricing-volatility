"""Implied volatility and construction of a clean market smile."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr


def black_price(forward, strike, maturity, volatility, discount=1.0, option_type="call"):
    """Black (1976) price, vectorized over every argument."""
    forward, strike = np.asarray(forward, dtype=float), np.asarray(strike, dtype=float)
    sign = np.where(np.asarray(option_type) == "call", 1.0, -1.0)
    st = np.maximum(np.asarray(volatility, dtype=float) * np.sqrt(maturity), 1e-12)
    d1 = np.log(forward / strike) / st + 0.5 * st
    return discount * sign * (forward * ndtr(sign * d1) - strike * ndtr(sign * (d1 - st)))


def black_vega(forward, strike, maturity, volatility, discount=1.0):
    st = np.asarray(volatility, dtype=float) * np.sqrt(maturity)
    d1 = np.log(np.asarray(forward, dtype=float) / strike) / st + 0.5 * st
    return discount * forward * np.sqrt(maturity) * np.exp(-0.5 * d1**2) / np.sqrt(2.0 * np.pi)


def implied_volatility(price, forward, strike, maturity, discount=1.0, option_type="call"):
    """Invert Black by bisection, then polish with Newton. NaN if no solution."""
    price, forward, strike, maturity, discount, option_type = np.broadcast_arrays(
        price, forward, strike, maturity, discount, option_type)
    sign = np.where(option_type == "call", 1.0, -1.0)
    intrinsic = discount * np.maximum(sign * (forward - strike), 0.0)
    ceiling = discount * np.where(sign > 0, forward, strike)
    valid = (price > intrinsic) & (price < ceiling)

    low, high = np.full(price.shape, 1e-4), np.full(price.shape, 5.0)
    for _ in range(40):
        mid = 0.5 * (low + high)
        too_low = black_price(forward, strike, maturity, mid, discount, option_type) < price
        low, high = np.where(too_low, mid, low), np.where(too_low, high, mid)
    vol = 0.5 * (low + high)
    for _ in range(2):
        vega = black_vega(forward, strike, maturity, vol, discount)
        error = black_price(forward, strike, maturity, vol, discount, option_type) - price
        vol = np.clip(vol - np.where(vega > 1e-10, error / np.maximum(vega, 1e-10), 0.0), low, high)
    vol = np.where(valid & (vol < 4.99), vol, np.nan)
    return float(vol) if vol.ndim == 0 else vol


def early_exercise_premium(spot, strike, maturity, rate, carry, volatility, option_type, steps=150):
    """American minus European price on the same binomial tree, vectorized.

    ``carry`` is r - q, with q a continuous dividend yield. Taking the difference
    of two prices from one tree cancels most of the discretization error.
    """
    strike, volatility, option_type = np.broadcast_arrays(
        np.asarray(strike, dtype=float), np.asarray(volatility, dtype=float), option_type)
    sign = np.where(option_type == "call", 1.0, -1.0)[:, None]
    strike, volatility = strike[:, None], volatility[:, None]
    dt = maturity / steps
    # The drift sits in the nodes, which keeps probabilities valid at low volatility.
    up = np.exp(volatility * np.sqrt(dt))
    p = (1.0 - 1.0 / up) / (up - 1.0 / up)
    discount = np.exp(-rate * dt)

    def exercise(step):
        moves = 2.0 * np.arange(step + 1) - step
        level = spot * np.exp(carry * step * dt + volatility * np.sqrt(dt) * moves)
        return np.maximum(sign * (level - strike), 0.0)

    european = american = exercise(steps)
    for step in range(steps - 1, -1, -1):
        european = discount * (p * european[:, 1:] + (1.0 - p) * european[:, :-1])
        american = discount * (p * american[:, 1:] + (1.0 - p) * american[:, :-1])
        american = np.maximum(american, exercise(step))
    return (american - european)[:, 0]


def european_equivalent(price, spot, forward, strike, maturity, rate, option_type, iterations=4):
    """Remove the early-exercise premium from American prices.

    Fixed point: the premium depends on the volatility, which is read from the
    price without the premium. It converges quickly because the premium is small.
    """
    discount, carry = np.exp(-rate * maturity), np.log(forward / spot) / maturity
    european = np.asarray(price, dtype=float)
    for _ in range(iterations):
        vol = implied_volatility(european, forward, strike, maturity, discount, option_type)
        premium = early_exercise_premium(spot, strike, maturity, rate, carry,
                                         np.where(np.isfinite(vol), vol, 0.2), option_type)
        european = price - premium
    return european


def implied_forward(calls: pd.DataFrame, puts: pd.DataFrame, spot: float, rate: float, maturity: float,
                    american: bool = False, n_strikes: int = 10) -> float:
    """Median of K + (C - P) / DF over the strikes closest to the spot.

    The forward carries the dividends expected by the market, so no dividend
    forecast is needed. Parity only holds for European prices: American quotes
    are first converted, which itself needs a forward, hence the iteration.
    """
    pairs = calls.merge(puts, on="strike", suffixes=("_c", "_p"))
    pairs = pairs[(pairs["bid_c"] > 0) & (pairs["bid_p"] > 0)]
    pairs = pairs.assign(distance=np.abs(pairs["strike"] / spot - 1.0)).sort_values("distance")
    # Single stocks have widely spaced strikes: widen the band to reach 4 pairs.
    pairs = pairs[pairs["distance"] < max(0.05, min(0.15, pairs["distance"].iloc[:4].max() + 1e-9))]
    if len(pairs) < 3:
        raise ValueError("not enough two-sided quotes near the money")
    pairs = pairs.iloc[:n_strikes]
    strike, growth = pairs["strike"].to_numpy(), np.exp(rate * maturity)
    call_mid = (0.5 * (pairs["bid_c"] + pairs["ask_c"])).to_numpy()
    put_mid = (0.5 * (pairs["bid_p"] + pairs["ask_p"])).to_numpy()
    forward = float(np.median(strike + (call_mid - put_mid) * growth))
    for _ in range(4 if american else 0):
        call, put = (european_equivalent(mid, spot, forward, strike, maturity, rate, side)
                     for mid, side in ((call_mid, "call"), (put_mid, "put")))
        forward = float(np.median(strike + (call - put) * growth))
    return forward


def build_smiles(chain: pd.DataFrame, max_vol_spread: float = 0.03, max_std: float = 3.0,
                 min_quotes: int = 8, american: bool | None = None) -> pd.DataFrame:
    """Turn a raw option chain into clean out-of-the-money implied volatilities.

    Filters: positive bid, bid-ask worth less than ``max_vol_spread`` in
    volatility, strikes within ``max_std`` standard deviations, and volatilities
    consistent with the median of their neighbours. Only
    out-of-the-money options are kept: they are the most liquid.

    When ``american`` is true, the early-exercise premium is removed and ``mid``
    is the European-equivalent price. By default every ticker is American except
    Yahoo index symbols, which start with "^" (SPX, NDX, RUT are European).
    """
    if american is None:
        american = not str(chain["ticker"].iloc[0]).startswith("^")
    frames = []
    for expiry, group in chain.groupby("expiry"):
        spot, rate, maturity = (float(group[c].iloc[0]) for c in ("spot", "rate", "maturity"))
        discount = float(np.exp(-rate * maturity))
        calls, puts = (group[group["option_type"] == side] for side in ("call", "put"))
        try:
            forward = implied_forward(calls, puts, spot, rate, maturity, american)
        except ValueError:
            continue
        otm = pd.concat([puts[puts["strike"] < forward], calls[calls["strike"] >= forward]])
        otm = otm[(otm["bid"] > 0) & (otm["ask"] > otm["bid"])].copy()
        if otm.empty:
            continue
        args = (forward, otm["strike"].to_numpy(), maturity, discount, otm["option_type"].to_numpy())
        otm["mid"] = 0.5 * (otm["bid"] + otm["ask"])
        raw_vol = implied_volatility(otm["mid"].to_numpy(), *args)
        if american:
            otm["mid"] = european_equivalent(otm["mid"].to_numpy(), spot, forward, args[1], maturity, rate, args[4])
        otm["iv"] = implied_volatility(otm["mid"].to_numpy(), *args)
        otm["early_exercise_vol"] = raw_vol - otm["iv"]
        otm["iv_spread"] = (implied_volatility(otm["ask"].to_numpy(), *args)
                            - implied_volatility(otm["bid"].to_numpy(), *args))
        otm["forward"], otm["discount"] = forward, discount
        otm["k"] = np.log(otm["strike"] / forward)
        near = otm.loc[otm["k"].abs().nsmallest(6).index, "iv"].median()
        otm = otm[(otm["iv_spread"] < max_vol_spread) & (otm["k"].abs() < max_std * near * np.sqrt(maturity))]
        otm = otm.sort_values("strike")
        # Stale quotes stand out from their neighbours by far more than the bid-ask.
        gap = (otm["iv"] - otm["iv"].rolling(7, center=True).median()).abs()
        otm = otm[~(gap > np.maximum(0.005, 2.0 * otm["iv_spread"]))]
        if len(otm) >= min_quotes:
            frames.append(otm)
    if not frames:
        raise ValueError("No usable quotes. Yahoo often returns empty bids outside market hours: "
                         "retry while the market is open or use a saved snapshot.")
    smiles = pd.concat(frames, ignore_index=True)
    smiles["vega"] = black_vega(smiles["forward"], smiles["strike"], smiles["maturity"],
                                smiles["iv"], smiles["discount"])
    return smiles[["expiry", "maturity", "strike", "k", "option_type", "forward", "discount", "mid",
                   "iv", "iv_spread", "early_exercise_vol", "vega"]].sort_values(["maturity", "strike"], ignore_index=True)


def thin_smiles(smiles: pd.DataFrame, per_expiry: int = 25) -> pd.DataFrame:
    """Keep at most ``per_expiry`` quotes per maturity, evenly spaced in k.

    Without this, the calibration is dominated by the expiry with most strikes.
    """
    kept = []
    for _, group in smiles.groupby("maturity"):
        targets = np.linspace(group["k"].min(), group["k"].max(), per_expiry)
        rows = np.unique(np.abs(group["k"].to_numpy()[:, None] - targets).argmin(axis=0))
        kept.append(group.iloc[rows])
    return pd.concat(kept, ignore_index=True)


def atm_term_structure(smiles: pd.DataFrame) -> pd.DataFrame:
    """ATM-forward volatility and skew (d sigma / d k at k = 0) per maturity."""
    rows = []
    for (expiry, maturity), group in smiles.groupby(["expiry", "maturity"]):
        band = 0.75 * group["iv"].median() * np.sqrt(maturity)
        near = group[group["k"].abs() < band]
        if len(near) < 4:
            near = group.loc[group["k"].abs().nsmallest(6).index]
        _, slope, level = np.polyfit(near["k"], near["iv"], 2)
        rows.append([expiry, maturity, group["forward"].iloc[0], level, slope, len(group)])
    return pd.DataFrame(rows, columns=["expiry", "maturity", "forward", "atm_vol", "skew", "n_quotes"])
