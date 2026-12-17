"""Delta hedging of a book of vanilla options, with a daily P&L explanation.

The book holds options of one maturity, valued at their implied volatility. It is
hedged with the underlying and financed at the risk-free rate, so it starts from
zero wealth: its final wealth is the P&L of the strategy.

Over each step the P&L is split as

    delta     (option delta + shares) dS      gamma   1/2 gamma dS^2
    vega      vega dsigma                     theta   theta dt
    vanna     vanna dS dsigma                 volga   1/2 volga dsigma^2
    carry     interest on cash, dividends     costs   transaction costs
    unexplained                               what the Greeks miss

and the pieces add up exactly to the total.

Every function accepts one path or many (one column per path). Times are in
years; volatilities and rates are decimals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import ndtr

COMPONENTS = ("delta", "gamma", "vega", "theta", "vanna", "volga", "carry", "costs", "unexplained")

# Name -> function of (strike, width) returning legs (quantity, type, strike).
STRATEGIES = {
    "Call": lambda k, w: ((1, "call", k),),
    "Put": lambda k, w: ((1, "put", k),),
    "Straddle": lambda k, w: ((1, "call", k), (1, "put", k)),
    "Strangle": lambda k, w: ((1, "call", k + w), (1, "put", k - w)),
    "Call spread": lambda k, w: ((1, "call", k), (-1, "call", k + w)),
    "Risk reversal": lambda k, w: ((1, "call", k + w), (-1, "put", k - w)),
    "Butterfly": lambda k, w: ((1, "call", k - w), (-2, "call", k), (1, "call", k + w)),
}


def book_payoff(legs, spot):
    return sum(q * np.maximum((1 if kind == "call" else -1) * (spot - k), 0.0) for q, kind, k in legs)


def book_greeks(legs, spot, remaining, volatility, rate, dividend_yield=0.0):
    """Value and Greeks of the book, vectorized over spots and volatilities.

    Same units as ``pricing.vanilla.greeks``: per 1.00 of volatility, per year.
    """
    spot, volatility = np.broadcast_arrays(np.asarray(spot, dtype=float), np.asarray(volatility, dtype=float))
    if remaining <= 0 or np.any(spot <= 0) or np.any(volatility <= 0):
        raise ValueError("spot, volatility and remaining maturity must be strictly positive.")
    root = np.sqrt(remaining)
    total = {name: np.zeros(spot.shape) for name in ("value", "delta", "gamma", "vega", "theta", "vanna", "volga")}
    for quantity, kind, strike in legs:
        sign = {"call": 1.0, "put": -1.0}[kind]
        d1 = (np.log(spot / strike) + (rate - dividend_yield + 0.5 * volatility**2) * remaining) / (volatility * root)
        d2 = d1 - volatility * root
        asset, cash = spot * np.exp(-dividend_yield * remaining), strike * np.exp(-rate * remaining)
        density = np.exp(-0.5 * d1**2) / np.sqrt(2.0 * np.pi)
        vega = asset * density * root
        leg = {
            "value": sign * (asset * ndtr(sign * d1) - cash * ndtr(sign * d2)),
            "delta": sign * asset / spot * ndtr(sign * d1),
            "gamma": asset * density / (spot**2 * volatility * root),
            "vega": vega,
            "theta": (-0.5 * asset * density * volatility / root
                      + sign * (dividend_yield * asset * ndtr(sign * d1) - rate * cash * ndtr(sign * d2))),
            "vanna": -asset / spot * density * d2 / volatility,
            "volga": vega * d1 * d2 / volatility,
        }
        for name, value in leg.items():
            total[name] += quantity * value
    return total


@dataclass(frozen=True, eq=False)
class HedgeResult:
    """``components[name]`` has one row per step; levels have one more row."""

    times: np.ndarray
    spots: np.ndarray
    values: np.ndarray
    shares: np.ndarray             # held during each step
    components: dict

    @property
    def total(self):
        return sum(self.components.values())

    @property
    def final(self):
        """P&L at the end: a number per path."""
        return self.total.sum(axis=0)

    def explained(self):
        """Sum of each component over the life of the hedge."""
        return {name: value.sum(axis=0) for name, value in self.components.items()}

    def frame(self, path=0):
        """Step-by-step table of one path, dated at the end of each step."""
        pick = lambda a: a[:, path] if a.ndim == 2 else a
        data = {"time": self.times[1:], "spot": pick(self.spots)[1:], "option": pick(self.values)[1:],
                "shares": pick(self.shares)}
        data |= {name: pick(value) for name, value in self.components.items()}
        data["total"] = pick(self.total)
        return pd.DataFrame(data)


def hedge_book(legs, maturity, times, spots, implied_volatility, rate, dividend_yield=0.0,
               hedge_volatility=None, every=1, band=0.0, cost_bps=0.0, hedged=True) -> HedgeResult:
    """Hold ``legs`` from the first to the last date and hedge them in delta.

    ``spots`` has one row per date. ``implied_volatility`` is a number or an array
    of the same shape: it values the book. The delta uses ``hedge_volatility``
    when given, the implied volatility otherwise. The hedge is revised every
    ``every`` steps, and only if the delta has drifted by more than ``band``.
    Costs are in basis points of the traded amount, including the final unwind.
    """
    times, spots = np.asarray(times, dtype=float), np.asarray(spots, dtype=float)
    if times.ndim != 1 or len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("times must be strictly increasing, with at least two dates.")
    if spots.shape[0] != len(times) or np.any(~np.isfinite(spots)) or np.any(spots <= 0):
        raise ValueError("one strictly positive spot is needed per date.")
    if times[-1] > maturity + 1e-9:
        raise ValueError("the hedge cannot last longer than the options.")
    if every < 1 or int(every) != every or band < 0 or cost_bps < 0:
        raise ValueError("every must be a positive integer; band and cost_bps must be non-negative.")
    implied = np.broadcast_to(np.asarray(implied_volatility, dtype=float).reshape(
        (-1,) + (1,) * (spots.ndim - 1)) if np.ndim(implied_volatility) == 1 else implied_volatility, spots.shape)

    steps = len(times) - 1
    components = {name: np.zeros((steps, *spots.shape[1:])) for name in COMPONENTS}
    values, held = np.zeros(spots.shape), np.zeros((steps, *spots.shape[1:]))
    cost_rate = cost_bps / 1e4
    shares = np.zeros(spots.shape[1:])
    cash = None

    for k in range(steps):
        s, dt, remaining = spots[k], times[k + 1] - times[k], maturity - times[k]
        g = book_greeks(legs, s, remaining, implied[k], rate, dividend_yield)
        values[k] = g["value"]
        if cash is None:
            cash = -g["value"]
        trade = np.zeros_like(shares)
        if hedged and k % every == 0:
            delta = g["delta"] if hedge_volatility is None else book_greeks(
                legs, s, remaining, hedge_volatility, rate, dividend_yield)["delta"]
            drift = -delta - shares
            trade = drift if k == 0 else np.where(np.abs(drift) > band, drift, 0.0)
        cost = cost_rate * np.abs(trade) * s
        shares = shares + trade
        cash = cash - trade * s - cost
        held[k] = shares

        move, new_remaining = spots[k + 1] - s, maturity - times[k + 1]
        if new_remaining > 1e-9:
            vol_move = implied[k + 1] - implied[k]
            after = book_greeks(legs, spots[k + 1], new_remaining, implied[k + 1], rate, dividend_yield)["value"]
        else:  # at expiry only the payoff is left: volatility no longer matters
            vol_move, after = np.zeros_like(move), book_payoff(legs, spots[k + 1])
        values[k + 1] = after
        interest = cash * np.expm1(rate * dt)
        dividends = shares * s * np.expm1(dividend_yield * dt)
        cash = cash + interest + dividends
        if k == steps - 1:
            cost = cost + cost_rate * np.abs(shares) * spots[k + 1]

        explained = {"delta": g["delta"] * move, "gamma": 0.5 * g["gamma"] * move**2, "vega": g["vega"] * vol_move,
                     "theta": g["theta"] * dt, "vanna": g["vanna"] * move * vol_move,
                     "volga": 0.5 * g["volga"] * vol_move**2}
        for name, value in explained.items():
            components[name][k] = value
        components["unexplained"][k] = after - g["value"] - sum(explained.values())
        components["delta"][k] += shares * move
        components["carry"][k] = interest + dividends
        components["costs"][k] = -cost
    return HedgeResult(times, spots, values, held, components)


def simulate_spots(spot, volatility, maturity, steps, n_paths=1, drift=0.0, seed=0):
    """Geometric Brownian paths: (times, spots) with ``steps + 1`` rows."""
    rng = np.random.default_rng(seed)
    dt = maturity / steps
    moves = (drift - 0.5 * volatility**2) * dt + volatility * np.sqrt(dt) * rng.standard_normal((steps, n_paths))
    logs = np.vstack([np.zeros((1, n_paths)), np.cumsum(moves, axis=0)])
    return np.linspace(0.0, maturity, steps + 1), spot * np.exp(logs)


def realized_volatility(spots, dt):
    """Annualized, without subtracting the mean return."""
    return np.sqrt(np.mean(np.diff(np.log(spots), axis=0) ** 2, axis=0) / dt)


def rolling_hedge(closes: pd.Series, implied: pd.Series, strategy="Straddle", days=21, width=0.05,
                  quantity=-1.0, rate=0.03, every=1, cost_bps=1.0) -> pd.DataFrame:
    """Trade the same at-the-money strategy again and again on past prices.

    A new position is opened every ``days`` trading days, hedged, and held to
    expiry. ``implied`` is in decimals. Each trade is for 100 of underlying, so
    the P&L is in % of the spot at inception. One row per trade.
    """
    data = pd.DataFrame({"spot": closes, "implied": implied}).dropna()
    if len(data) <= days:
        raise ValueError("the price history is too short.")
    legs = tuple((quantity * q, kind, k) for q, kind, k in STRATEGIES[strategy](100.0, 100.0 * width))
    times, rows = np.arange(days + 1) / 252, []
    for start in range(0, len(data) - days, days):
        window = data.iloc[start:start + days + 1]
        spots = 100.0 * window["spot"].to_numpy() / window["spot"].iloc[0]
        result = hedge_book(legs, times[-1], times, spots, window["implied"].to_numpy(), rate, every=every,
                            cost_bps=cost_bps)
        rows.append({"start": window.index[0], "end": window.index[-1], "implied": window["implied"].iloc[0],
                     "realized": float(realized_volatility(spots, 1 / 252)), "premium": float(result.values[0]),
                     **{name: float(v) for name, v in result.explained().items()}, "total": float(result.final)})
    return pd.DataFrame(rows)
