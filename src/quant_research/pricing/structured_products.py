"""Payoff building blocks for common structured and exotic products.

These functions describe contractual payoffs only. They do not value issuer
credit, funding, transaction costs, or the market value of early termination.
"""

from __future__ import annotations

import numpy as np


def _positive_finite(name: str, value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return float(value)


def vanilla_payoff(final_price: float, strike: float, option_type: str = "call") -> float:
    """European call/put intrinsic value at maturity."""
    final_price = _positive_finite("final_price", final_price)
    strike = _positive_finite("strike", strike)
    option_type = option_type.lower()
    if option_type == "call":
        return max(final_price - strike, 0.0)
    if option_type == "put":
        return max(strike - final_price, 0.0)
    raise ValueError("option_type must be 'call' or 'put'.")


def digital_cash_payoff(
    final_price: float,
    strike: float,
    cash_amount: float,
    option_type: str = "call",
    equality_pays: bool = False,
) -> float:
    """Cash-or-nothing payoff; equality at strike is configurable."""
    final_price = _positive_finite("final_price", final_price)
    strike = _positive_finite("strike", strike)
    if not np.isfinite(cash_amount) or cash_amount < 0:
        raise ValueError("cash_amount must be finite and non-negative.")
    option_type = option_type.lower()
    if option_type == "call":
        hit = final_price >= strike if equality_pays else final_price > strike
    elif option_type == "put":
        hit = final_price <= strike if equality_pays else final_price < strike
    else:
        raise ValueError("option_type must be 'call' or 'put'.")
    return float(cash_amount if hit else 0.0)


def barrier_option_payoff(
    price_path,
    strike: float,
    barrier: float,
    option_type: str = "call",
    barrier_type: str = "down-and-out",
    rebate: float = 0.0,
) -> float:
    """Discrete-monitoring knock-in/out vanilla payoff along one price path.

    ``price_path`` must include all contractual monitoring observations,
    including the final fixing. A rebate is paid at maturity on an out event.
    """
    path = np.asarray(price_path, dtype=float)
    if path.ndim != 1 or path.size == 0 or not np.all(np.isfinite(path)) or np.any(path <= 0):
        raise ValueError("price_path must be a non-empty 1-D array of positive finite prices.")
    strike = _positive_finite("strike", strike)
    barrier = _positive_finite("barrier", barrier)
    if not np.isfinite(rebate) or rebate < 0:
        raise ValueError("rebate must be finite and non-negative.")

    kind = barrier_type.lower()
    hit = {
        "up-and-out": np.any(path >= barrier),
        "down-and-out": np.any(path <= barrier),
        "up-and-in": np.any(path >= barrier),
        "down-and-in": np.any(path <= barrier),
    }
    if kind not in hit:
        raise ValueError("barrier_type must be up-and-out, down-and-out, up-and-in, or down-and-in.")
    out = kind.endswith("out")
    if out and hit[kind]:
        return float(rebate)
    if not out and not hit[kind]:
        return 0.0
    return vanilla_payoff(float(path[-1]), strike, option_type)


def binary_coupon_payoff(
    observed_level: float,
    trigger_level: float,
    coupon: float,
    direction: str = "above",
) -> float:
    """Single observation contingent coupon (memory is handled by the caller)."""
    observed_level = _positive_finite("observed_level", observed_level)
    trigger_level = _positive_finite("trigger_level", trigger_level)
    if not np.isfinite(coupon) or coupon < 0:
        raise ValueError("coupon must be finite and non-negative.")
    direction = direction.lower()
    if direction not in {"above", "below"}:
        raise ValueError("direction must be 'above' or 'below'.")
    condition = observed_level >= trigger_level if direction == "above" else observed_level <= trigger_level
    return float(coupon if condition else 0.0)


def worst_of_call_payoff(
    final_prices,
    initial_prices,
    strike_performance: float = 1.0,
    notional: float = 1.0,
) -> float:
    """Worst-of call on normalized performances of a multi-asset basket."""
    final = np.asarray(final_prices, dtype=float)
    initial = np.asarray(initial_prices, dtype=float)
    if final.ndim != 1 or initial.shape != final.shape or final.size < 2:
        raise ValueError("final_prices and initial_prices must be matching 1-D arrays with at least two assets.")
    if not np.all(np.isfinite(final)) or np.any(final <= 0):
        raise ValueError("final_prices must be positive and finite.")
    if not np.all(np.isfinite(initial)) or np.any(initial <= 0):
        raise ValueError("initial_prices must be positive and finite.")
    strike_performance = _positive_finite("strike_performance", strike_performance)
    if not np.isfinite(notional) or notional < 0:
        raise ValueError("notional must be finite and non-negative.")
    worst_performance = float(np.min(final / initial))
    return float(notional * max(worst_performance - strike_performance, 0.0))


def reverse_convertible_redemption(
    final_prices,
    initial_prices,
    notional: float,
    knock_in_observed: bool,
    strike_performance: float = 1.0,
) -> float:
    """Simplified worst-of reverse-convertible principal redemption.

    Principal is returned unless the barrier was observed and the worst
    performer finishes below the strike; then redemption follows its final
    performance. Coupons and issuer default are excluded.
    """
    final = np.asarray(final_prices, dtype=float)
    initial = np.asarray(initial_prices, dtype=float)
    if final.ndim != 1 or initial.shape != final.shape or final.size == 0:
        raise ValueError("final_prices and initial_prices must be matching non-empty 1-D arrays.")
    if not np.all(np.isfinite(final)) or np.any(final <= 0) or not np.all(np.isfinite(initial)) or np.any(initial <= 0):
        raise ValueError("All asset prices must be positive and finite.")
    notional = _positive_finite("notional", notional)
    strike_performance = _positive_finite("strike_performance", strike_performance)
    worst_performance = float(np.min(final / initial))
    if knock_in_observed and worst_performance < strike_performance:
        return float(notional * worst_performance)
    return float(notional)


def _simulate_paths(
    spot: float, maturity: float, risk_free_rate: float, dividend_yield: float,
    volatility: float, n_paths: int, n_steps: int, seed: int,
    model: str = "Black-Scholes",
    jump_intensity: float = 0.5, jump_mean: float = -0.08,
    jump_volatility: float = 0.12,
):
    """Simulate risk-neutral single-asset paths for the supported models."""
    spot = _positive_finite("spot", spot)
    maturity = _positive_finite("maturity", maturity)
    if volatility <= 0 or not np.isfinite(volatility):
        raise ValueError("volatility must be finite and positive.")
    if n_paths < 2 or n_steps < 1:
        raise ValueError("n_paths must be at least 2 and n_steps at least 1.")

    rng = np.random.default_rng(seed)
    dt = maturity / n_steps
    z = rng.standard_normal((n_steps, n_paths))
    log_increments = (
        (risk_free_rate - dividend_yield - 0.5 * volatility**2) * dt
        + volatility * np.sqrt(dt) * z
    )

    if model == "Merton Jump Diffusion":
        if jump_intensity < 0 or jump_volatility < 0:
            raise ValueError("Jump intensity and jump volatility must be non-negative.")
        jumps_n = rng.poisson(jump_intensity * dt, size=(n_steps, n_paths))
        jump_sum = jumps_n * jump_mean + np.sqrt(jumps_n) * jump_volatility * rng.standard_normal((n_steps, n_paths))
        jump_mean_multiplier = np.exp(jump_mean + 0.5 * jump_volatility**2) - 1.0
        log_increments += jump_sum - jump_intensity * jump_mean_multiplier * dt
    elif model != "Black-Scholes (constant volatility)":
        raise ValueError(f"Unsupported volatility model: {model}")

    log_paths = np.vstack([
        np.full(n_paths, np.log(spot)),
        np.log(spot) + np.cumsum(log_increments, axis=0),
    ])
    return np.exp(log_paths), dt


def _barrier_survival_weights(log_paths, log_barrier, dt, volatility, barrier_type):
    """Brownian-bridge survival weights for continuously monitored GBM barriers."""
    down = barrier_type.startswith("down")
    x0, x1 = log_paths[:-1], log_paths[1:]
    above = (x0 > log_barrier) & (x1 > log_barrier)
    below = (x0 < log_barrier) & (x1 < log_barrier)
    same_side = above if down else below
    distance0 = np.abs(x0 - log_barrier)
    distance1 = np.abs(x1 - log_barrier)
    p_hit = np.exp(-2.0 * distance0 * distance1 / (volatility**2 * dt))
    interval_survival = np.where(same_side, 1.0 - p_hit, 0.0)
    return np.prod(interval_survival, axis=0)


def price_structured_product_mc(
    product: str,
    spot: float,
    strike: float,
    maturity: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
    barrier: float | None = None,
    payout: float = 1.0,
    barrier_type: str = "down-and-in",
    option_type: str = "put",
    n_paths: int = 20_000,
    n_steps: int = 100,
    seed: int = 42,
    volatility_model: str = "Black-Scholes (constant volatility)",
    jump_intensity: float = 0.5,
    jump_mean: float = -0.08,
    jump_volatility: float = 0.12,
) -> float:
    """Risk-neutral Monte Carlo price for barrier, digital, and binary payoffs.

    Barrier Brownian-bridge weighting is enabled only for constant-volatility
    GBM. Merton paths use discrete barrier observations because jump crossings
    require a jump-aware bridge model.
    """
    paths, dt = _simulate_paths(
        spot, maturity, risk_free_rate, dividend_yield, volatility,
        n_paths, n_steps, seed, volatility_model, jump_intensity,
        jump_mean, jump_volatility,
    )
    final = paths[-1]
    product = product.lower()

    if product in {"digital call", "digital put", "asset-or-nothing call", "asset-or-nothing put", "binary coupon"}:
        call = option_type == "call" if product == "binary coupon" else product.endswith("call")
        hit = final >= strike if call else final < strike
        asset_digital = product.startswith("asset-or-nothing")
        payoffs = (final if asset_digital else payout) * hit.astype(float)
    elif product == "barrier option":
        if barrier is None:
            raise ValueError("barrier is required for a barrier option.")
        barrier = _positive_finite("barrier", barrier)
        kind = barrier_type.lower()
        if kind not in {"up-and-in", "up-and-out", "down-and-in", "down-and-out"}:
            raise ValueError("Invalid barrier_type.")
        vanilla = np.maximum(final - strike, 0.0) if option_type == "call" else np.maximum(strike - final, 0.0)

        if volatility_model == "Black-Scholes (constant volatility)":
            survival = _barrier_survival_weights(np.log(paths), np.log(barrier), dt, volatility, kind)
            hit_weight = 1.0 - survival
        else:
            touched = np.max(paths, axis=0) >= barrier if kind.startswith("up") else np.min(paths, axis=0) <= barrier
            hit_weight = touched.astype(float)
            survival = 1.0 - hit_weight
        knock_in = kind.endswith("in")
        payoffs = vanilla * (hit_weight if knock_in else survival)
    elif product == "worst-of call":
        # Two names use the supplied spot and a second reference level of equal size.
        raise ValueError("Worst-of requires price_worst_of_mc and a correlation input.")
    else:
        raise ValueError("product must be Barrier Option, Digital Call/Put, or Binary Coupon.")

    return float(np.exp(-risk_free_rate * maturity) * np.mean(payoffs))
