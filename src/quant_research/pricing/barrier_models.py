"""Pricing and Greeks of single-asset European barrier options.

Three independent engines share the same conventions and cross-check each other:

* ``barrier_bs_price``  - closed form (Reiner-Rubinstein), Black-Scholes;
* ``barrier_pde_price`` - Crank-Nicolson, Black-Scholes or local volatility;
* ``barrier_mc_price``  - Monte Carlo, Black-Scholes, Merton, Heston or local
  volatility.

Conventions
-----------
* Continuous monitoring unless stated otherwise, no rebate.
* A barrier that is already touched at inception (spot <= H for a down barrier,
  spot >= H for an up barrier) is knocked: "out" is worth 0, "in" is a vanilla.
* Rates, dividend yield and volatility are annualized decimals.
* Greeks are per unit: vega per 1.00 of volatility, rho per 1.00 of rate, theta
  per year of elapsed time (same units as ``vanilla.greeks``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded
from scipy.special import ndtr
from scipy.stats import poisson

BARRIER_TYPES = ("down-and-in", "down-and-out", "up-and-in", "up-and-out")
MC_MODELS = ("black-scholes", "merton", "heston", "local-vol")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _validate(spot, strike, barrier, maturity, volatility, barrier_type, option_type):
    for name, value in (
        ("spot", spot), ("strike", strike), ("barrier", barrier),
        ("maturity", maturity), ("volatility", volatility),
    ):
        value = np.asarray(value, dtype=float)
        if value.size == 0 or not np.all(np.isfinite(value)) or np.any(value <= 0):
            raise ValueError(f"{name} must be finite and strictly positive.")
    if barrier_type not in BARRIER_TYPES:
        raise ValueError(f"barrier_type must be one of {BARRIER_TYPES}.")
    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'.")


def _payoff(final, strike, option_type):
    sign = 1.0 if option_type == "call" else -1.0
    return np.maximum(sign * (final - strike), 0.0)


def is_knocked(spot, barrier, barrier_type):
    """True where the barrier is already touched at the given spot."""
    spot = np.asarray(spot, dtype=float)
    return spot <= barrier if barrier_type.startswith("down") else spot >= barrier


def _like_input(spot, values):
    """Return a float for a scalar spot, an array otherwise."""
    return float(np.ravel(values)[0]) if np.ndim(spot) == 0 else values


def _vanilla(s, strike, maturity, r, q, sigma, option_type):
    sign = 1.0 if option_type == "call" else -1.0
    st = sigma * np.sqrt(maturity)
    d1 = (np.log(s / strike) + (r - q + 0.5 * sigma**2) * maturity) / st
    return sign * (
        s * np.exp(-q * maturity) * ndtr(sign * d1)
        - strike * np.exp(-r * maturity) * ndtr(sign * (d1 - st))
    )


# ---------------------------------------------------------------------------
# 1. Closed form
# ---------------------------------------------------------------------------
def barrier_bs_price(
    spot, strike, barrier, maturity, risk_free_rate, volatility,
    dividend_yield=0.0, barrier_type="down-and-in", option_type="put",
):
    """Reiner-Rubinstein price. ``spot`` may be a scalar or an array.

    The knock-in is priced with the image (reflection) terms A, B, C, D of the
    usual textbook presentation; the knock-out follows from in-out parity.
    """
    _validate(spot, strike, barrier, maturity, volatility, barrier_type, option_type)
    s = np.atleast_1d(np.asarray(spot, dtype=float))
    r, q, sigma, h = risk_free_rate, dividend_yield, volatility, barrier
    down, call = barrier_type.startswith("down"), option_type == "call"
    phi = 1.0 if call else -1.0
    eta = 1.0 if down else -1.0
    st = sigma * np.sqrt(maturity)
    mu = (r - q - 0.5 * sigma**2) / sigma**2
    df_s, df_k = s * np.exp(-q * maturity), strike * np.exp(-r * maturity)

    def direct(level):  # terms A (level=K) and B (level=H)
        x = np.log(s / level) / st + (1.0 + mu) * st
        return phi * (df_s * ndtr(phi * x) - df_k * ndtr(phi * (x - st)))

    def image(log_level):  # terms C (H^2/(S K)) and D (H/S)
        y = log_level / st + (1.0 + mu) * st
        return phi * (
            df_s * (h / s) ** (2.0 * (mu + 1.0)) * ndtr(eta * y)
            - df_k * (h / s) ** (2.0 * mu) * ndtr(eta * (y - st))
        )

    a, b = direct(strike), direct(h)
    c, d = image(np.log(h**2 / (s * strike))), image(np.log(h / s))
    if down == call:  # down call / up put: the barrier is on the losing side
        simple = strike > h if call else strike < h
        knock_in = c if simple else a - b + d
    else:             # down put / up call: the barrier is on the winning side
        everything_knocks = strike <= h if down else strike >= h
        knock_in = a if everything_knocks else b - c + d

    vanilla = _vanilla(s, strike, maturity, r, q, sigma, option_type)
    knock_in = np.where(is_knocked(s, h, barrier_type), vanilla, knock_in)
    knock_in = np.clip(knock_in, 0.0, vanilla)
    price = knock_in if barrier_type.endswith("in") else vanilla - knock_in
    return _like_input(spot, price)


def discrete_monitoring_barrier(barrier, volatility, monitoring_interval, barrier_type):
    """Broadie-Glasserman-Kou shifted barrier for discrete monitoring.

    A discretely monitored barrier is harder to touch, so it behaves like a
    continuous barrier moved away from the spot by exp(0.5826 sigma sqrt(dt)).
    """
    sign = -1.0 if barrier_type.startswith("down") else 1.0
    return barrier * np.exp(sign * 0.5826 * volatility * np.sqrt(monitoring_interval))


# ---------------------------------------------------------------------------
# 2. Local volatility surface
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LocalVolSurface:
    """Dupire local volatility of a smooth parametric implied-vol surface.

    With y = ln(K / F_T):
        sigma_imp(y, T) = atm + skew * W * tanh(y / W) + term_slope * sqrt(T)
    The tanh (W = 0.5) keeps the wings bounded. This is a teaching surface, not
    a calibration. ``spot`` is the market spot that anchors the surface; it must
    stay fixed when the option spot is bumped.
    """

    spot: float
    risk_free_rate: float
    dividend_yield: float
    atm_volatility: float
    skew: float = -0.15
    term_slope: float = 0.0

    _WING = 0.5
    _MIN_VOL, _MAX_VOL = 0.02, 2.0

    def shifted(self, size):
        """Same surface with the ATM volatility moved by ``size``."""
        return replace(self, atm_volatility=self.atm_volatility + size)

    def _forward(self, maturity):
        return self.spot * np.exp((self.risk_free_rate - self.dividend_yield) * maturity)

    def implied_vol(self, strike, maturity):
        y = np.log(np.asarray(strike, dtype=float) / self._forward(maturity))
        vol = (self.atm_volatility + self.skew * self._WING * np.tanh(y / self._WING)
               + self.term_slope * np.sqrt(maturity))
        if np.any(vol <= self._MIN_VOL):
            raise ValueError("skew/term slope produce a non-positive implied volatility.")
        return vol

    def local_vol(self, level, time):
        """Dupire formula in total implied variance w(y, T) = sigma_imp^2 T."""
        t = max(float(time), 1e-6)
        y = np.log(np.asarray(level, dtype=float) / self._forward(t))
        sigma = self.implied_vol(level, t)
        tanh = np.tanh(y / self._WING)
        sigma_y = self.skew * (1.0 - tanh**2)
        sigma_yy = -2.0 * self.skew * tanh * (1.0 - tanh**2) / self._WING
        w = sigma**2 * t
        w_y = 2.0 * sigma * sigma_y * t
        w_yy = 2.0 * t * (sigma_y**2 + sigma * sigma_yy)
        w_t = sigma**2 + sigma * self.term_slope * np.sqrt(t)
        density = (1.0 - y * w_y / w
                   + 0.25 * (-0.25 - 1.0 / w + (y / w) ** 2) * w_y**2
                   + 0.5 * w_yy)
        # Outside the no-arbitrage region the ratio is meaningless: cap it.
        local_var = np.where(density > 1e-4, w_t / np.maximum(density, 1e-4), self._MAX_VOL**2)
        return np.sqrt(np.clip(local_var, self._MIN_VOL**2, self._MAX_VOL**2))


# ---------------------------------------------------------------------------
# 3. PDE
# ---------------------------------------------------------------------------
def _crank_nicolson(lo, hi, barrier_side, strike, maturity, r, q, sigma, surface,
                    option_type, space_steps, time_steps):
    """Value on a log-spot grid; ``barrier_side`` in {None, 'low', 'high'}."""
    x = np.linspace(np.log(lo), np.log(hi), space_steps + 1)
    s, dx = np.exp(x), (x[-1] - x[0]) / space_steps
    # Average the payoff over each cell to remove the kink-position error.
    nodes = np.linspace(-0.5, 0.5, 21)[:, None] * dx
    weights = np.ones(21)
    weights[[0, -1]] = 0.5
    v = np.average(_payoff(np.exp(x + nodes), strike, option_type), axis=0, weights=weights)

    def far_value(level, tau):
        # Deep in/out of the money on the far side: discounted forward payoff.
        return _payoff(level * np.exp(-q * tau), strike * np.exp(-r * tau), option_type)

    def boundaries(tau):
        low = 0.0 if barrier_side == "low" else far_value(s[0], tau)
        high = 0.0 if barrier_side == "high" else far_value(s[-1], tau)
        return low, high

    def operator(tau):
        # tau is time to maturity; local vol is a function of calendar time.
        vol = sigma if surface is None else surface.local_vol(s[1:-1], maturity - tau)
        half_var = 0.5 * np.broadcast_to(vol, (space_steps - 1,)) ** 2
        drift = r - q - half_var
        return (half_var / dx**2 - drift / (2 * dx), -2 * half_var / dx**2 - r,
                half_var / dx**2 + drift / (2 * dx))

    # Rannacher start: four implicit half steps damp the oscillations
    # caused by the payoff discontinuity at the barrier, then Crank-Nicolson.
    dt = maturity / time_steps
    schedule = [(0.5 * dt, 1.0)] * 4 + [(dt, 0.5)] * (time_steps - 2)
    tau = 0.0
    v[0], v[-1] = boundaries(0.0)
    for step, theta in schedule:
        low, diag, up = operator(tau + 0.5 * step)
        explicit = (1.0 - theta) * step
        rhs = v[1:-1] + explicit * (low * v[:-2] + diag * v[1:-1] + up * v[2:])
        tau += step
        v_low, v_high = boundaries(tau)
        implicit = theta * step
        rhs[0] += implicit * low[0] * v_low
        rhs[-1] += implicit * up[-1] * v_high
        bands = np.zeros((3, space_steps - 1))
        bands[0, 1:] = -implicit * up[:-1]
        bands[1] = 1.0 - implicit * diag
        bands[2, :-1] = -implicit * low[1:]
        v = np.concatenate(([v_low], solve_banded((1, 1), bands, rhs), [v_high]))
    return x, v


def barrier_pde_price(
    spot, strike, barrier, maturity, risk_free_rate, volatility,
    dividend_yield=0.0, barrier_type="down-and-in", option_type="put",
    local_vol_surface=None, space_steps=400, time_steps=200,
):
    """Crank-Nicolson price; one solve prices every spot of an array.

    The knock-out is solved with an absorbing node placed exactly on H. The
    knock-in is vanilla minus knock-out, both from the same PDE so that parity
    also holds under local volatility. When a surface is given it replaces
    ``volatility``, which then only sizes the grid.
    """
    _validate(spot, strike, barrier, maturity, volatility, barrier_type, option_type)
    if space_steps < 20 or time_steps < 10:
        raise ValueError("space_steps >= 20 and time_steps >= 10 are required.")
    s = np.atleast_1d(np.asarray(spot, dtype=float))
    down = barrier_type.startswith("down")
    width = np.exp(6.0 * volatility * np.sqrt(maturity) + 0.1)
    low = min(s.min(), strike, barrier) / width
    high = max(s.max(), strike, barrier) * width
    common = (strike, maturity, risk_free_rate, dividend_yield, volatility,
              local_vol_surface, option_type, space_steps, time_steps)

    alive = ~is_knocked(s, barrier, barrier_type)
    out = np.zeros_like(s)
    if alive.any():
        bounds = (barrier, high, "low") if down else (low, barrier, "high")
        x, v = _crank_nicolson(*bounds, *common)
        out[alive] = CubicSpline(x, v)(np.log(s[alive]))
    if barrier_type.endswith("out"):
        return _like_input(spot, np.maximum(out, 0.0))
    if local_vol_surface is None:
        vanilla = _vanilla(s, strike, maturity, risk_free_rate, dividend_yield, volatility, option_type)
    else:
        x, v = _crank_nicolson(low, high, None, *common)
        vanilla = CubicSpline(x, v)(np.log(s))
    return _like_input(spot, np.maximum(vanilla - out, 0.0))


# ---------------------------------------------------------------------------
# 4. Monte Carlo
# ---------------------------------------------------------------------------
def barrier_mc_price(
    spot, strike, barrier, maturity, risk_free_rate, volatility,
    dividend_yield=0.0, barrier_type="down-and-in", option_type="put",
    model="black-scholes", n_paths=20_000, n_steps=100, seed=42,
    monitoring="continuous",
    jump_intensity=0.5, jump_mean=-0.08, jump_volatility=0.12,
    mean_reversion=2.0, long_run_volatility=None, vol_of_vol=0.4, correlation=-0.7,
    local_vol_surface=None,
):
    """Monte Carlo price, standard error and risk-neutral touch probability.

    Returns a dict with ``price``, ``standard_error`` and ``touch_probability``;
    each is an array when ``spot`` is an array (all spots share the same random
    numbers, which is what makes bumped Greeks usable).

    ``monitoring="continuous"`` weights each path by its Brownian-bridge survival
    probability. The bridge is exact for Black-Scholes. For Heston and local
    volatility it freezes the variance over one step; for Merton it covers the
    diffusion part and jumps are placed at the start of the step.
    ``monitoring="discrete"`` only looks at the simulation dates.

    With continuous monitoring the payoff of the last step is replaced by its
    conditional expectation, the closed-form price over one step. This smooths
    the payoff kink, without which a Monte Carlo gamma is mostly noise.
    """
    _validate(spot, strike, barrier, maturity, volatility, barrier_type, option_type)
    if model not in MC_MODELS:
        raise ValueError(f"model must be one of {MC_MODELS}.")
    if monitoring not in {"continuous", "discrete"}:
        raise ValueError("monitoring must be 'continuous' or 'discrete'.")
    if n_paths < 2 or n_steps < 1:
        raise ValueError("n_paths >= 2 and n_steps >= 1 are required.")
    if model == "merton" and (jump_intensity < 0 or jump_volatility < 0):
        raise ValueError("jump intensity and jump volatility must be non-negative.")
    if model == "local-vol" and local_vol_surface is None:
        raise ValueError("local-vol requires a local_vol_surface.")
    if model == "heston":
        if long_run_volatility is None:
            long_run_volatility = volatility
        if min(mean_reversion, vol_of_vol, long_run_volatility) < 0 or not -1 <= correlation <= 1:
            raise ValueError("invalid Heston parameters.")

    s0 = np.atleast_1d(np.asarray(spot, dtype=float))
    dt = maturity / n_steps
    carry = risk_free_rate - dividend_yield
    side = 1.0 if barrier_type.startswith("down") else -1.0
    # Signed log-distance to the barrier at inception: > 0 while alive.
    start = side * np.log(s0 / barrier)[:, None]
    rng = np.random.default_rng(seed)

    if model == "merton":
        # Inverse-CDF Poisson draws consume the same number of uniforms for any
        # maturity, so common random numbers survive a maturity bump.
        mean_jumps = jump_intensity * dt
        cdf = poisson.cdf(np.arange(int(mean_jumps + 10 * np.sqrt(mean_jumps)) + 12), mean_jumps)
        compensator = jump_intensity * (np.exp(jump_mean + 0.5 * jump_volatility**2) - 1.0)

    totals = np.zeros((3, s0.size))  # sum pv, sum pv^2, sum touched
    remaining = n_paths
    while remaining > 0:
        n = min(remaining, 20_000)
        remaining -= n
        # Log-return since inception. Only local vol makes it depend on spot.
        ret = np.zeros((s0.size if model == "local-vol" else 1, n))
        variance = np.full(n, volatility**2)
        survival = np.repeat((start > 0).astype(float), n, axis=1)

        for i in range(n_steps):
            z = rng.standard_normal(n)
            if model == "local-vol":
                log_levels = np.log(s0)[:, None] + ret
                grid = np.linspace(log_levels.min() - 1e-9, log_levels.max() + 1e-9, 400)
                vols = local_vol_surface.local_vol(np.exp(grid), (i + 0.5) * dt)
                step_var = np.interp(log_levels, grid, vols) ** 2 * dt
            elif model == "heston":
                v_pos = np.maximum(variance, 0.0)  # full truncation
                step_var = v_pos * dt
                z_var = correlation * z + np.sqrt(1.0 - correlation**2) * rng.standard_normal(n)
                variance = (variance + mean_reversion * (long_run_volatility**2 - v_pos) * dt
                            + vol_of_vol * np.sqrt(step_var) * z_var)
            else:
                step_var = volatility**2 * dt

            if model == "merton":
                jumps = np.searchsorted(cdf, rng.random(n))
                ret = (ret - compensator * dt + jumps * jump_mean
                       + np.sqrt(jumps) * jump_volatility * rng.standard_normal(n))
                if monitoring == "continuous":
                    survival *= start + side * ret > 0

            if i == n_steps - 1 and monitoring == "continuous":
                level = s0[:, None] * np.exp(ret)
                # The 5% floor only matters when the Heston variance hits zero.
                step_vol = np.sqrt(np.maximum(step_var / dt, 0.05**2))
                out_type = barrier_type.removesuffix("in") + "out" if barrier_type.endswith("in") else barrier_type
                pv = survival * barrier_bs_price(
                    level, strike, barrier, dt, risk_free_rate, step_vol,
                    dividend_yield, out_type, option_type)
                if barrier_type.endswith("in"):
                    pv = _vanilla(level, strike, dt, risk_free_rate, dividend_yield,
                                  step_vol, option_type) - pv
                pv = np.exp(-risk_free_rate * (maturity - dt)) * pv

            before = start + side * ret
            ret = ret + carry * dt - 0.5 * step_var + np.sqrt(step_var) * z
            after = start + side * ret
            if monitoring == "continuous":
                exponent = 2.0 * np.maximum(before, 0.0) * np.maximum(after, 0.0)
                survival *= -np.expm1(-exponent / np.maximum(step_var, 1e-300))
            survival *= after > 0

        touched = 1.0 - survival
        if monitoring == "discrete":
            active = touched if barrier_type.endswith("in") else survival
            pv = (np.exp(-risk_free_rate * maturity)
                  * _payoff(s0[:, None] * np.exp(ret), strike, option_type) * active)
        totals += np.stack([pv.sum(axis=1), (pv**2).sum(axis=1), touched.sum(axis=1)])

    mean = totals[0] / n_paths
    sample_var = np.maximum(totals[1] / n_paths - mean**2, 0.0) * n_paths / (n_paths - 1)
    return {
        "price": _like_input(spot, mean),
        "standard_error": _like_input(spot, np.sqrt(sample_var / n_paths)),
        "touch_probability": _like_input(spot, totals[2] / n_paths),
    }


# ---------------------------------------------------------------------------
# 5. Greeks
# ---------------------------------------------------------------------------
def barrier_greeks(
    spot, strike, barrier, maturity, risk_free_rate, volatility,
    dividend_yield=0.0, barrier_type="down-and-in", option_type="put",
    method="analytic", **engine_kwargs,
):
    """Price, delta, gamma, vega, theta and rho by bump-and-reprice.

    ``method`` is "analytic", "pde" or "mc"; ``engine_kwargs`` go to the engine.

    The price has a kink (or a jump in its slope) at the barrier. A central
    difference that straddles H mixes the live and the knocked regimes and
    returns a meaningless delta and a gamma spike of order 1/h, so the stencil
    becomes one-sided whenever H lies within one bump of the spot.

    Vega is a parallel move: Heston bumps the initial and long-run volatility
    together, local vol shifts the whole implied surface.
    """
    _validate(spot, strike, barrier, maturity, volatility, barrier_type, option_type)
    engines = {"analytic": barrier_bs_price, "pde": barrier_pde_price, "mc": barrier_mc_price}
    if method not in engines:
        raise ValueError("method must be 'analytic', 'pde' or 'mc'.")

    def value(s, vol=volatility, t=maturity, r=risk_free_rate):
        kwargs = dict(engine_kwargs)
        surface = kwargs.get("local_vol_surface")
        if surface is not None:
            kwargs["local_vol_surface"] = replace(
                surface, atm_volatility=surface.atm_volatility + vol - volatility,
                risk_free_rate=surface.risk_free_rate + r - risk_free_rate)
        if kwargs.get("long_run_volatility") is not None:
            kwargs["long_run_volatility"] += vol - volatility
        result = engines[method](
            spot=s, strike=strike, barrier=barrier, maturity=t, risk_free_rate=r,
            volatility=vol, dividend_yield=dividend_yield,
            barrier_type=barrier_type, option_type=option_type, **kwargs)
        return result["price"] if method == "mc" else result

    s = np.atleast_1d(np.asarray(spot, dtype=float))
    h = s * {"analytic": 1e-3, "pde": 2.5e-3, "mc": 1.5e-2}[method]
    h_vol = min({"analytic": 1e-3, "pde": 1e-3, "mc": 5e-3}[method], 0.2 * volatility)
    h_t = min(1.0 / 365.0, 0.1 * maturity)
    h_r = 1e-4

    knocked = is_knocked(s, barrier, barrier_type)
    live_side = 1.0 if barrier_type.startswith("down") else -1.0
    away = np.where(knocked, -live_side, live_side)  # direction leaving H
    one_sided = np.abs(s - barrier) <= h
    # Central stencil (S-h, S, S+h) or one-sided (S, S+h', S+2h') with h' = +/-h.
    first = np.where(one_sided, s + away * h, s + h)
    second = np.where(one_sided, s + 2.0 * away * h, s - h)
    v0, v1, v2 = np.split(value(np.concatenate([s, first, second])), 3)
    delta = np.where(one_sided, away * (-3.0 * v0 + 4.0 * v1 - v2), v1 - v2) / (2.0 * h)
    gamma = np.where(one_sided, v0 - 2.0 * v1 + v2, v1 - 2.0 * v0 + v2) / h**2

    greeks = {
        "price": v0, "delta": delta, "gamma": gamma,
        "vega": (value(s, vol=volatility + h_vol) - value(s, vol=volatility - h_vol)) / (2.0 * h_vol),
        "theta": (value(s, t=maturity - h_t) - value(s, t=maturity + h_t)) / (2.0 * h_t),
        "rho": (value(s, r=risk_free_rate + h_r) - value(s, r=risk_free_rate - h_r)) / (2.0 * h_r),
    }
    return {name: _like_input(spot, values) for name, values in greeks.items()}
