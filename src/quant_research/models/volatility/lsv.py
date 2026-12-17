"""Local and local-stochastic volatility simulation (particle method).

    dX / X = L(X, t) sqrt(v) dW      X = S / F (a martingale)
    dv     = kappa (theta - v) dt + mixing * xi sqrt(v) dZ

Gyongy's theorem: the model reprices the implied surface if
    L(x, t)^2 = sigma_loc(x, t)^2 / E[v_t | X_t = x].
The conditional expectation is estimated from the simulated particles themselves
(Guyon & Henry-Labordere). With ``mixing = 0`` the variance is deterministic,
L sqrt(v) = sigma_loc, and the model is pure local volatility.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from quant_research.models.volatility.fourier import Heston
from quant_research.models.volatility.implied import implied_volatility
from quant_research.models.volatility.local_vol import SSVISurface


@dataclass(frozen=True, eq=False)
class SimulatedPaths:
    times: np.ndarray
    log_moneyness: np.ndarray      # ln(S_t / F_t), shape (n_steps + 1, n_paths)
    leverage: list                 # (k grid, L(k)) at each step
    surface: SSVISurface

    def spot(self):
        return self.surface.forward(self.times)[:, None] * np.exp(self.log_moneyness)

    def _index(self, t):
        return int(np.abs(self.times - t).argmin())

    def implied_vol(self, k, maturity):
        """Implied volatility of simulated vanillas, from OTM payoffs."""
        i = self._index(maturity)
        return _smile(np.exp(self.log_moneyness[i]), k, self.times[i])

    def forward_implied_vol(self, k, start, end):
        """Smile seen at inception of the forward-start ratio X_end / X_start."""
        i, j = self._index(start), self._index(end)
        ratio = np.exp(self.log_moneyness[j] - self.log_moneyness[i])
        return _smile(ratio, k, self.times[j] - self.times[i])


@dataclass(frozen=True, eq=False)
class LSV:
    """Calibrated LSV model, ready to be simulated by ``basket_models``."""

    heston: Heston                 # its vol of variance already includes the mixing
    times: np.ndarray
    leverage: list
    surface: SSVISurface
    settings: dict

    def factor(self, k, t):
        """L at log-forward-moneyness ``k`` and time ``t`` (constant over a step)."""
        step = int(np.clip(np.searchsorted(self.times, t, side="right") - 1, 0, len(self.leverage) - 1))
        return np.interp(k, *self.leverage[step])

    def shifted(self, size):
        """Same Heston dynamics, leverage recalibrated on the shifted surface."""
        return calibrate_lsv(self.surface.shifted(size), **self.settings)


def calibrate_lsv(surface, heston, maturity, mixing=0.5, n_steps=100, n_paths=40_000, seed=7) -> LSV:
    """Find the leverage that makes the LSV model reprice ``surface``."""
    paths = simulate_lsv(surface, heston, maturity, mixing, n_steps, n_paths, seed)
    settings = dict(heston=heston, maturity=maturity, mixing=mixing, n_steps=n_steps, n_paths=n_paths, seed=seed)
    return LSV(replace(heston, xi=mixing * heston.xi), paths.times, paths.leverage, surface, settings)


def _smile(terminal, k, maturity):
    strikes = np.exp(np.atleast_1d(np.asarray(k, dtype=float)))
    side = np.where(strikes >= 1.0, "call", "put")
    sign = np.where(strikes >= 1.0, 1.0, -1.0)
    terminal = terminal / terminal.mean()  # removes the residual martingale noise
    prices = np.array([np.maximum(s * (terminal - x), 0.0).mean() for s, x in zip(sign, strikes)])
    return implied_volatility(prices, 1.0, strikes, maturity, 1.0, side)


def _conditional_mean(x, y, n_bins=60):
    """E[y | x] on equally populated bins: returns bin centers and means."""
    order = np.argsort(x)
    edges = np.linspace(0, x.size, n_bins + 1).astype(int)
    xs, ys = x[order], y[order]
    counts = np.diff(edges)
    centers = np.add.reduceat(xs, edges[:-1]) / counts
    means = np.add.reduceat(ys, edges[:-1]) / counts
    return centers, means


def simulate_lsv(surface: SSVISurface, heston: Heston, maturity, mixing=1.0, n_steps=100,
                 n_paths=50_000, seed=42) -> SimulatedPaths:
    """Simulate the LSV model with antithetic paths and log-Euler steps."""
    if not 0.0 <= mixing:
        raise ValueError("mixing must be non-negative.")
    if n_steps < 2 or n_paths < 2000:
        raise ValueError("n_steps >= 2 and n_paths >= 2000 are required.")
    rng = np.random.default_rng(seed)
    half = n_paths // 2
    n = 2 * half
    # Quadratic time grid: the short end of the surface moves fastest.
    times = maturity * np.linspace(0.0, 1.0, n_steps + 1) ** 1.5
    xi, rho = mixing * heston.xi, heston.rho
    x, v = np.zeros(n), np.full(n, heston.v0)
    history = np.empty((n_steps + 1, n))
    history[0] = 0.0
    leverage = []

    for i, dt in enumerate(np.diff(times)):
        v_pos = np.maximum(v, 0.0)  # full truncation
        if i == 0:
            centers, expected = np.array([-1e-9, 1e-9]), np.full(2, heston.v0)
        else:
            centers, expected = _conditional_mean(x, v_pos)
        width = max(6.0 * float(surface.implied_vol_k(0.0, max(times[i + 1], 1e-3))) * np.sqrt(times[i + 1]), 0.02)
        grid = np.linspace(-width, width, 301)
        local = surface.local_vol_k(grid, 0.5 * (times[i] + times[i + 1]))
        factor = local / np.sqrt(np.maximum(np.interp(grid, centers, expected), 1e-8))
        leverage.append((grid, factor))

        z = rng.standard_normal((2, half))
        z_spot, z_perp = np.concatenate([z[0], -z[0]]), np.concatenate([z[1], -z[1]])
        z_var = rho * z_spot + np.sqrt(1.0 - rho**2) * z_perp
        vol = np.interp(x, grid, factor) * np.sqrt(v_pos)
        x = x - 0.5 * vol**2 * dt + vol * np.sqrt(dt) * z_spot
        v = v + heston.kappa * (heston.theta - v_pos) * dt + xi * np.sqrt(v_pos * dt) * z_var
        history[i + 1] = x
    return SimulatedPaths(times, history, leverage, surface)
