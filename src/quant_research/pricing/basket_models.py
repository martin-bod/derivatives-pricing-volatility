"""Worst-of and best-of products on a few correlated stocks.

The performance of the basket is that of its worst (or best) stock, each one
measured from its own initial fixing:

    W_t = min_i S_i(t) / S_i(0)        B_t = max_i S_i(t) / S_i(0)

* ``basket_option`` - call or put on W_T or B_T, by Monte Carlo;
* ``basket_option_bs`` - the same with constant volatilities, in closed form
  (Stulz 1982 for two stocks, Johnson 1987 for more): the benchmark;
* ``basket_note`` - any ``Note`` of ``autocallable_models`` written on W or B.

Conventions
-----------
* Levels are fractions of the initial fixings, prices fractions of the notional.
* All stocks are quoted in the currency of the product (no quanto effect).
* Each stock follows its own volatility model: constant, local, Merton, Heston,
  Bates or local-stochastic. The spot Brownian motions have a constant
  correlation. The single-stock options calibrate each model, but nothing in them
  says what the correlation is: it is an input.
* The variance of a stock is driven by its own spot shock and by independent
  noise. Two variances are therefore correlated through the spots only, and the
  full correlation matrix is always valid.
* Monte Carlo functions also accept a single stock, which gives an ordinary
  option or note under the same models.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.stats import multivariate_normal, poisson

from quant_research.pricing.autocallable_models import Note, settle_note

BASKETS = ("worst-of", "best-of")


@dataclass(frozen=True)
class Asset:
    """One stock and its dynamics.

    ``surface`` (``local_vol(level, time)``, initial level = 1) or ``model``
    (Merton, Heston, Bates of ``models.volatility.fourier``, or ``LSV``) replaces
    the constant ``volatility``.
    """

    volatility: float
    dividend_yield: float = 0.0
    surface: Any = None
    spot: float = 1.0
    model: Any = None

    def __post_init__(self):
        if self.surface is not None and self.model is not None:
            raise ValueError("give a local volatility surface or a model, not both.")
        if not np.isfinite(self.volatility) or self.volatility <= 0:
            raise ValueError("volatility must be finite and strictly positive.")
        if not np.isfinite(self.spot) or self.spot <= 0:
            raise ValueError("spot must be finite and strictly positive.")
        if not np.isfinite(self.dividend_yield):
            raise ValueError("dividend yield must be finite.")

    def shifted(self, size):
        """Same asset with its volatility moved by ``size``."""
        surface = None if self.surface is None else self.surface.shifted(size)
        model = None if self.model is None else self.model.shifted(size)
        return replace(self, volatility=self.volatility + size, surface=surface, model=model)


def correlation_matrix(correlation, n):
    """Build and check the matrix from one number or a full matrix."""
    matrix = np.array(correlation, dtype=float)
    if matrix.ndim == 0:
        matrix = np.full((n, n), float(matrix))
        np.fill_diagonal(matrix, 1.0)
    if matrix.shape != (n, n) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"a {n} x {n} correlation matrix is required.")
    if not np.allclose(matrix, matrix.T) or not np.allclose(np.diag(matrix), 1.0) or np.abs(matrix).max() > 1 + 1e-12:
        raise ValueError("correlations must be symmetric and lie between -1 and 1.")
    if np.linalg.eigvalsh(matrix)[0] < -1e-10:
        raise ValueError("these correlations are not compatible with each other.")
    return matrix


def _check(basket, assets, correlation, minimum=1):
    if basket not in BASKETS:
        raise ValueError(f"basket must be one of {BASKETS}.")
    if len(assets) < minimum:
        raise ValueError(f"at least {minimum} asset(s) are required.")
    return correlation_matrix(correlation, len(assets))


# ---------------------------------------------------------------------------
# 1. Closed form with constant volatilities
# ---------------------------------------------------------------------------
def basket_option_bs(basket, option_type, strike, maturity, assets, correlation, risk_free_rate):
    """European call or put on the worst or best performance, Black-Scholes.

    A call on the worst pays S_i - K when S_i is the lowest and is above K. Each
    term is a joint normal probability, taken under the measure of S_i for the
    stock leg and under the risk-neutral measure for the strike leg.
    """
    matrix = _check(basket, assets, correlation, minimum=2)
    if strike <= 0 or maturity <= 0:
        raise ValueError("strike and maturity must be strictly positive.")
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")
    n, worst = len(assets), basket == "worst-of"
    vol = np.array([a.volatility for a in assets])
    q = np.array([a.dividend_yield for a in assets])
    spot = np.array([a.spot for a in assets])
    cov = matrix * np.outer(vol, vol) * maturity
    mean = np.log(spot) + (risk_free_rate - q) * maturity - 0.5 * np.diag(cov)

    def probability(transform, center, thresholds):
        """P(transform @ log S > thresholds)."""
        return float(multivariate_normal.cdf(transform @ center - thresholds, np.zeros(len(thresholds)),
                                             transform @ cov @ transform.T, allow_singular=True))

    def call(k):
        total, eye = 0.0, np.eye(n)
        for i in range(n):
            others = [j for j in range(n) if j != i]
            # S_i is the extreme one: S_j > S_i (worst) or S_j < S_i (best).
            ranking = (1 if worst else -1) * (eye[others] - eye[i])
            center = mean + cov[:, i]  # drift under the measure of S_i
            if k is None:
                transform, levels = ranking, np.zeros(n - 1)
            else:
                transform, levels = np.vstack([eye[i], ranking]), np.r_[np.log(k), np.zeros(n - 1)]
            total += spot[i] * np.exp(-q[i] * maturity) * probability(transform, center, levels)
        if k is None:
            return total  # value of receiving the extreme performance itself
        sign = 1.0 if worst else -1.0
        p = probability(sign * eye, mean, np.full(n, sign * np.log(k)))
        return total - k * np.exp(-risk_free_rate * maturity) * (p if worst else 1.0 - p)

    value = call(strike)
    if option_type == "put":
        value += strike * np.exp(-risk_free_rate * maturity) - call(None)
    return max(value, 0.0)


# ---------------------------------------------------------------------------
# 2. Correlated Monte Carlo
# ---------------------------------------------------------------------------
class _Dynamics:
    """Volatility and jumps of one asset along the paths."""

    def __init__(self, asset, rate, n):
        self.asset, self.model, self.carry = asset, asset.model, rate - asset.dividend_yield
        self.leverage = getattr(self.model, "factor", None)
        process = getattr(self.model, "heston", self.model)  # an LSV model contains a Heston process
        self.heston = process if hasattr(process, "kappa") else None
        self.variance = np.full(n, process.v0) if self.heston else None
        self.jumps = process if getattr(process, "jump_intensity", 0.0) > 0 else None

    def volatility(self, x, start, dt):
        if self.asset.surface is not None:
            grid = np.linspace(x.min() - 1e-9, x.max() + 1e-9, 400)
            return np.interp(x, grid, self.asset.surface.local_vol(np.exp(grid), start + 0.5 * dt))
        if self.heston is None:
            return np.full_like(x, self.asset.volatility if self.model is None else self.model.volatility)
        vol = np.sqrt(np.maximum(self.variance, 0.0))
        if self.leverage is not None:
            vol = vol * self.leverage(x - self.carry * start, start + 0.5 * dt)
        return vol

    def drift(self):
        if self.jumps is None:
            return self.carry
        m = self.jumps
        return self.carry - m.jump_intensity * (np.exp(m.jump_mean + 0.5 * m.jump_volatility**2) - 1.0)

    def update_variance(self, z_spot, z_own, dt):
        """Euler step with full truncation (Lord, Koekkoek & van Dijk)."""
        m, v = self.heston, np.maximum(self.variance, 0.0)
        shock = m.rho * z_spot + np.sqrt(1.0 - m.rho**2) * z_own
        self.variance = self.variance + m.kappa * (m.theta - v) * dt + m.xi * np.sqrt(v * dt) * shock

    def jump(self, uniform, normal, dt):
        """Sum of the log-jumps of the step; ``uniform`` sets their number."""
        m = self.jumps
        mean = m.jump_intensity * dt
        # Inverse of the Poisson distribution by table: scipy's ppf is far slower.
        table = poisson.cdf(np.arange(int(mean + 10 * np.sqrt(mean) + 10)), mean)
        count = np.searchsorted(table, uniform)
        return count * m.jump_mean + np.sqrt(count) * m.jump_volatility * normal


def _simulate(dates, assets, matrix, rate, half, rng, steps_per_year, barrier=None, common_jumps=False):
    """Yield (levels, touched) at each date; ``levels`` has one row per asset.

    ``barrier`` is watched continuously on every asset, with a Brownian bridge
    per asset. The bridges are drawn independently, which is an approximation:
    it only matters when two stocks come close to the barrier in the same step.

    With ``common_jumps`` the stocks jump at the same dates (as far as their
    frequencies allow), but by independent amounts.
    """
    # Symmetric root: unique and smooth, so bumped correlations reuse the same
    # random numbers without noise, and a correlation of 1 is allowed.
    values, vectors = np.linalg.eigh(matrix)
    root = vectors @ np.diag(np.sqrt(np.maximum(values, 0.0))) @ vectors.T
    n_assets, n = len(assets), 2 * half
    x = np.repeat(np.log([[a.spot] for a in assets]), n, axis=1)
    dynamics = [_Dynamics(a, rate, n) for a in assets]
    drift = np.array([[d.drift()] for d in dynamics])
    mirror = lambda z: np.concatenate([z, -z], axis=-1)
    log_h = None if barrier is None else np.log(barrier)
    hit = np.zeros(n, dtype=bool) if barrier is None else (x <= log_h).any(axis=0)
    stepping = barrier is not None or any(a.surface is not None or a.model is not None for a in assets)
    previous = 0.0
    for date in dates:
        steps = max(int(np.ceil((date - previous) * steps_per_year)), 1) if stepping else 1
        dt = (date - previous) / steps
        for j in range(steps):
            z = mirror(root @ rng.standard_normal((n_assets, half)))
            vol = np.array([d.volatility(x[i], previous + j * dt, dt) for i, d in enumerate(dynamics)])
            new = x + (drift - 0.5 * vol**2) * dt + vol * np.sqrt(dt) * z
            for i, d in enumerate(dynamics):
                if d.heston is not None:
                    d.update_variance(z[i], mirror(rng.standard_normal(half)), dt)
            if barrier is not None:
                gap = np.maximum(x - log_h, 0.0) * np.maximum(new - log_h, 0.0)
                # The floor only matters when a stochastic variance reaches zero.
                hit = hit | (rng.random(x.shape) < np.exp(-2.0 * gap / np.maximum(vol**2 * dt, 1e-12))).any(axis=0)
            if any(d.jumps for d in dynamics):
                shared = rng.random(n)
                for i, d in enumerate(dynamics):
                    if d.jumps is not None:
                        uniform = shared if common_jumps else rng.random(n)
                        new[i] += d.jump(uniform, rng.standard_normal(n), dt)
                if barrier is not None:
                    hit = hit | (new <= log_h).any(axis=0)
            x = new
        previous = date
        yield np.exp(x), hit


def _extreme(basket, levels):
    return levels.min(axis=0) if basket == "worst-of" else levels.max(axis=0)


def basket_option(basket, option_type, strike, maturity, assets, correlation, risk_free_rate,
                  n_paths=100_000, steps_per_year=50, seed=42, common_jumps=False):
    """Monte Carlo price and standard error of a European worst-of or best-of option."""
    matrix = _check(basket, assets, correlation)
    if strike <= 0 or maturity <= 0:
        raise ValueError("strike and maturity must be strictly positive.")
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'.")
    half = (n_paths + 1) // 2
    paths = _simulate([maturity], assets, matrix, risk_free_rate, half, np.random.default_rng(seed), steps_per_year,
                      common_jumps=common_jumps)
    final = _extreme(basket, next(paths)[0])
    sign = 1.0 if option_type == "call" else -1.0
    value = np.exp(-risk_free_rate * maturity) * np.maximum(sign * (final - strike), 0.0)
    pairs = 0.5 * (value[:half] + value[half:])
    return {"price": float(pairs.mean()), "standard_error": float(pairs.std(ddof=1) / np.sqrt(half)),
            "exercise_probability": float((value > 0).mean())}


def basket_note(basket, note: Note, assets, correlation, risk_free_rate, issuer_spread=0.0,
                n_paths=100_000, steps_per_year=50, seed=42, common_jumps=False):
    """Monte Carlo value of a note on the worst or best performance.

    Same output as ``note_mc``, plus ``worst_probability``: how often each asset
    is the lowest one at maturity among the paths that end with a loss.
    """
    matrix = _check(basket, assets, correlation)
    continuous = note.monitoring == "continuous"
    if continuous and basket == "best-of":
        raise ValueError("a best-of barrier can only be observed at maturity.")
    half = (n_paths + 1) // 2
    last = {}

    def observations():
        for levels, hit in _simulate(note.times, assets, matrix, risk_free_rate, half, np.random.default_rng(seed),
                                     steps_per_year, note.protection_barrier if continuous else None,
                                     common_jumps):
            last["levels"] = levels
            yield _extreme(basket, levels), hit

    result = settle_note(note, observations(), 2 * half, risk_free_rate + issuer_spread)
    lowest = last["levels"].argmin(axis=0)[result["loss"]]
    result["worst_probability"] = np.bincount(lowest, minlength=len(assets)) / max(lowest.size, 1)
    return result


def basket_fair_coupon(basket, note: Note, *args, target=1.0, **kwargs):
    """Coupon per period that makes the note worth ``target`` (linear in the coupon)."""
    without = basket_note(basket, replace(note, coupon=0.0), *args, **kwargs)["price"]
    slope = basket_note(basket, replace(note, coupon=1.0), *args, **kwargs)["price"] - without
    if slope < 1e-6:
        raise ValueError("the coupon is almost never paid: no fair coupon exists.")
    if target < without:
        raise ValueError("the note is already worth more than the target without any coupon.")
    return (target - without) / slope


# ---------------------------------------------------------------------------
# 3. Sensitivities
# ---------------------------------------------------------------------------
def basket_sensitivities(price, assets, correlation, spot_bump=0.01, vol_bump=0.01, correlation_bump=0.02):
    """Bump and reprice with the same random numbers.

    ``price(assets, correlation)`` returns a number. The result holds ``delta``
    and ``vega`` (one per asset, per 1.00 of spot and of volatility) and
    ``correlation`` (per 1.00, every pair moved together).
    """
    matrix = correlation_matrix(correlation, len(assets))

    def move(i, changed):
        return [changed if j == i else a for j, a in enumerate(assets)]

    delta, vega = [], []
    for i, a in enumerate(assets):
        up, down = (price(move(i, replace(a, spot=a.spot * (1 + s * spot_bump))), matrix) for s in (1, -1))
        delta.append((up - down) / (2 * a.spot * spot_bump))
        up, down = (price(move(i, a.shifted(s * vol_bump)), matrix) for s in (1, -1))
        vega.append((up - down) / (2 * vol_bump))

    # Near a limit (correlation of 1, or incompatible values) the bump is one-sided.
    points = []
    for size in (correlation_bump, -correlation_bump):
        bumped = matrix + size * (1 - np.eye(len(assets)))
        try:
            points.append((size, price(assets, correlation_matrix(bumped, len(assets)))))
        except ValueError:
            points.append((0.0, price(assets, matrix)))
    (high, up), (low, down) = points
    slope = (up - down) / (high - low) if high > low else np.nan
    return {"delta": np.array(delta), "vega": np.array(vega), "correlation": slope}
