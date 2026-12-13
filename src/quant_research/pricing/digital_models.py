"""Pricing, Greeks and call-spread replication of European digital options.

``payoff_type`` is "cash-or-nothing" (pays ``payout``) or "asset-or-nothing"
(pays S_T). Units match ``vanilla.greeks``: vega per 1.00 of volatility, rho per
1.00 of rate, theta per year of elapsed time.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

PAYOFF_TYPES = ("cash-or-nothing", "asset-or-nothing")


def _validate(spot, strike, maturity, volatility, option_type):
    for name, value in (("spot", spot), ("strike", strike),
                        ("maturity", maturity), ("volatility", volatility)):
        value = np.asarray(value, dtype=float)
        if value.size == 0 or not np.all(np.isfinite(value)) or np.any(value <= 0):
            raise ValueError(f"{name} must be finite and strictly positive.")
    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'.")


def digital_greeks(
    spot, strike, maturity, risk_free_rate, volatility, dividend_yield=0.0,
    payout=1.0, option_type="call", payoff_type="cash-or-nothing",
):
    """Closed-form Black-Scholes price and Greeks. ``spot`` may be an array."""
    _validate(spot, strike, maturity, volatility, option_type)
    if payoff_type not in PAYOFF_TYPES:
        raise ValueError(f"payoff_type must be one of {PAYOFF_TYPES}.")
    s = np.asarray(spot, dtype=float)
    r, q, sigma, t = risk_free_rate, dividend_yield, volatility, maturity
    sign = 1.0 if option_type == "call" else -1.0
    st = sigma * np.sqrt(t)
    d1 = (np.log(s / strike) + (r - q + 0.5 * sigma**2) * t) / st
    d2 = d1 - st

    if payoff_type == "cash-or-nothing":
        unit = payout * np.exp(-r * t)
        density = sign * unit * np.exp(-0.5 * d2**2) / np.sqrt(2.0 * np.pi)
        price = unit * ndtr(sign * d2)
        delta = density / (s * st)
        gamma = -density * d1 / (s * st) ** 2
        vega = -density * d1 / sigma
        rho = -t * price + density * np.sqrt(t) / sigma
    else:
        unit = s * np.exp(-q * t)
        density = sign * unit * np.exp(-0.5 * d1**2) / np.sqrt(2.0 * np.pi)
        price = unit * ndtr(sign * d1)
        delta = price / s + density / (s * st)
        gamma = -density * d2 / (s * st) ** 2
        vega = -density * d2 / sigma
        rho = density * np.sqrt(t) / sigma
    # The Black-Scholes PDE gives theta from the other Greeks.
    theta = r * price - (r - q) * s * delta - 0.5 * sigma**2 * s**2 * gamma
    greeks = dict(price=price, delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)
    if np.ndim(spot) == 0:
        return {name: float(value) for name, value in greeks.items()}
    return greeks


def digital_price(*args, **kwargs):
    """Closed-form Black-Scholes price; same arguments as ``digital_greeks``."""
    return digital_greeks(*args, **kwargs)["price"]


def _vanilla(s, strike, maturity, r, q, sigma, sign):
    st = sigma * np.sqrt(maturity)
    d1 = (np.log(s / strike) + (r - q + 0.5 * sigma**2) * maturity) / st
    return sign * (s * np.exp(-q * maturity) * ndtr(sign * d1)
                   - strike * np.exp(-r * maturity) * ndtr(sign * (d1 - st)))


def digital_spread_price(
    spot, strike, maturity, risk_free_rate, volatility, dividend_yield=0.0,
    payout=1.0, option_type="call", width=1.0, skew=0.0, placement="centered",
):
    """Cash-or-nothing digital replicated by ``payout / width`` vanilla spreads.

    ``skew`` is d sigma_imp / d ln K, so that each leg is priced with
    sigma(K_i) = volatility + skew * ln(K_i / strike). As ``width`` -> 0 the
    result tends to the smile-consistent digital price.

    ``placement="centered"`` uses strikes K -/+ width/2. ``"conservative"`` puts
    the whole ramp on the out-of-the-money side of K, which over-replicates the
    payoff: this is how a seller books the digital.
    """
    _validate(spot, strike, maturity, volatility, option_type)
    if not 0 < width < strike:
        raise ValueError("width must be between 0 and the strike.")
    sign = 1.0 if option_type == "call" else -1.0
    offsets = {"centered": (-0.5, 0.5), "conservative": (-1.0, 0.0) if sign > 0 else (0.0, 1.0)}
    if placement not in offsets:
        raise ValueError("placement must be 'centered' or 'conservative'.")
    legs = []
    for offset in offsets[placement]:
        k = strike + offset * width
        vol = volatility + skew * np.log(k / strike)
        if vol <= 0:
            raise ValueError("skew and width produce a non-positive volatility.")
        legs.append(_vanilla(np.asarray(spot, dtype=float), k, maturity,
                             risk_free_rate, dividend_yield, vol, sign))
    price = sign * (legs[0] - legs[1]) * payout / width
    return float(price) if np.ndim(spot) == 0 else price


def digital_skew_price(
    spot, strike, maturity, risk_free_rate, volatility, dividend_yield=0.0,
    payout=1.0, option_type="call", skew=0.0,
):
    """Smile-consistent cash digital: -/+ dC/dK along the implied-vol smile.

    For a call: Q * [exp(-rT) N(d2) - vega_vanilla * d sigma / dK].
    With an equity skew (negative), the digital call is worth more than its flat
    Black-Scholes price, and the digital put less.
    """
    flat = digital_price(spot, strike, maturity, risk_free_rate, volatility,
                         dividend_yield, payout, option_type)
    s = np.asarray(spot, dtype=float)
    st = volatility * np.sqrt(maturity)
    d1 = (np.log(s / strike) + (risk_free_rate - dividend_yield) * maturity) / st + 0.5 * st
    vega = (s * np.exp(-dividend_yield * maturity) * np.exp(-0.5 * d1**2)
            / np.sqrt(2.0 * np.pi) * np.sqrt(maturity))
    sign = 1.0 if option_type == "call" else -1.0
    price = flat - sign * payout * vega * skew / strike
    return float(price) if np.ndim(spot) == 0 else price
