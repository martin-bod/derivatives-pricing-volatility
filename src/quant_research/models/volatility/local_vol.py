"""Arbitrage-free implied surface (SSVI) and its Dupire local volatility.

SSVI (Gatheral & Jacquier, 2014), with theta = ATM total variance:

    w(k, theta) = theta / 2 (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2))
    phi(theta)  = eta / (theta^gamma (1 + theta)^(1 - gamma))

There is no static arbitrage if theta increases with maturity and
eta (1 + |rho|) <= 2, 0 < gamma <= 1/2. Both are enforced by the calibration.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares


def _phi(theta, eta, gamma):
    return eta / (theta**gamma * (1.0 + theta) ** (1.0 - gamma))


def ssvi_variance(k, theta, rho, eta, gamma):
    x = _phi(theta, eta, gamma) * k
    return 0.5 * theta * (1.0 + rho * x + np.sqrt((x + rho) ** 2 + 1.0 - rho**2))


@dataclass(frozen=True, eq=False)
class SSVISurface:
    """``maturities``, ``thetas`` and ``forwards`` are the calibrated pillars."""

    spot: float
    maturities: np.ndarray
    thetas: np.ndarray
    forwards: np.ndarray
    rho: float
    eta: float
    gamma: float

    MIN_VOL, MAX_VOL = 0.01, 3.0

    def __post_init__(self):
        if np.any(np.diff(self.thetas) <= 0) or self.thetas[0] <= 0:
            raise ValueError("ATM total variance must be positive and increasing.")
        t = np.concatenate([[0.0], self.maturities])
        object.__setattr__(self, "_theta", PchipInterpolator(t, np.concatenate([[0.0], self.thetas])))
        object.__setattr__(self, "_log_carry", np.concatenate([[0.0], np.log(np.asarray(self.forwards) / self.spot)]))

    def shifted(self, size):
        """Move the one-year ATM volatility by ``size`` and the others in proportion.

        Scaling, unlike a parallel shift, keeps the total variance increasing.
        """
        return replace(self, thetas=self.thetas * (1.0 + size / float(self.implied_vol_k(0.0, 1.0))) ** 2)

    def theta(self, t):
        """ATM total variance; constant forward variance after the last pillar."""
        last = self.maturities[-1]
        slope = (self.thetas[-1] - self.thetas[-2]) / (last - self.maturities[-2])
        t = np.maximum(t, 1e-6)
        return np.where(t <= last, self._theta(np.minimum(t, last)), self.thetas[-1] + slope * (t - last))

    def theta_slope(self, t):
        step = 1e-4
        low = np.maximum(t - step, 1e-6)
        return (self.theta(t + step) - self.theta(low)) / (t + step - low)

    def forward(self, t):
        pillars = np.concatenate([[0.0], self.maturities])
        last_rate = self._log_carry[-1] / self.maturities[-1]
        return self.spot * np.exp(np.where(t <= pillars[-1], np.interp(t, pillars, self._log_carry), last_rate * t))

    def implied_vol_k(self, k, maturity):
        w = ssvi_variance(np.asarray(k, dtype=float), self.theta(maturity), self.rho, self.eta, self.gamma)
        return np.sqrt(w / maturity)

    def implied_vol(self, strike, maturity):
        return self.implied_vol_k(np.log(np.asarray(strike, dtype=float) / self.forward(maturity)), maturity)

    def density_factor(self, k, maturity):
        """g(k): the risk-neutral density is positive if and only if g > 0."""
        k, theta = np.asarray(k, dtype=float), self.theta(maturity)
        phi = _phi(theta, self.eta, self.gamma)
        z = phi * k + self.rho
        root = np.sqrt(z**2 + 1.0 - self.rho**2)
        w = ssvi_variance(k, theta, self.rho, self.eta, self.gamma)
        w_k = 0.5 * theta * phi * (self.rho + z / root)
        w_kk = 0.5 * theta * phi**2 * (1.0 - self.rho**2) / root**3
        return (1.0 - 0.5 * k * w_k / w) ** 2 - 0.25 * w_k**2 * (1.0 / w + 0.25) + 0.5 * w_kk

    def local_vol_k(self, k, t):
        """Dupire in (k, T): sigma_loc^2 = dw/dT / g(k)."""
        t = max(float(t), 1e-4)
        k, theta = np.asarray(k, dtype=float), self.theta(t)
        bump = 1e-4 * theta
        w_theta = (ssvi_variance(k, theta + bump, self.rho, self.eta, self.gamma)
                   - ssvi_variance(k, theta - bump, self.rho, self.eta, self.gamma)) / (2.0 * bump)
        variance = w_theta * self.theta_slope(t) / np.maximum(self.density_factor(k, t), 1e-6)
        return np.sqrt(np.clip(variance, self.MIN_VOL**2, self.MAX_VOL**2))

    def local_vol(self, level, time):
        """Same as ``local_vol_k`` at a spot level (interface of the barrier engines)."""
        return self.local_vol_k(np.log(np.asarray(level, dtype=float) / self.forward(max(time, 1e-4))), time)


def calibrate_ssvi(smiles: pd.DataFrame, spot: float) -> SSVISurface:
    """Fit (rho, eta, gamma) and one ATM variance per maturity on volatilities."""
    groups = list(smiles.groupby("maturity"))
    if len(groups) < 2:
        raise ValueError("At least two maturities are required.")
    maturities = np.array([t for t, _ in groups])
    k = [g["k"].to_numpy() for _, g in groups]
    iv = [g["iv"].to_numpy() for _, g in groups]
    atm = np.array([np.interp(0.0, x, y) for x, y in zip(k, iv)])

    def unpack(x):
        rho = np.tanh(x[0])
        eta = 2.0 / (1.0 + abs(rho)) / (1.0 + np.exp(-x[1]))
        gamma = 0.5 / (1.0 + np.exp(-x[2]))
        return rho, eta, gamma, np.cumsum(np.exp(x[3:]))

    def residuals(x):
        rho, eta, gamma, thetas = unpack(x)
        return np.concatenate([(np.sqrt(ssvi_variance(ki, theta, rho, eta, gamma) / t) - vol) / np.sqrt(len(ki))
                               for ki, vol, theta, t in zip(k, iv, thetas, maturities)])

    increments = np.maximum(np.diff(np.concatenate([[0.0], atm**2 * maturities])), 1e-6)
    start = np.concatenate([[-0.9, 0.5, 0.5], np.log(increments)])
    bounds = (np.concatenate([[-4, -8, -8], np.full(len(groups), -18.0)]),
              np.concatenate([[4, 8, 8], np.full(len(groups), 2.0)]))
    rho, eta, gamma, thetas = unpack(least_squares(residuals, start, bounds=bounds).x)
    forwards = np.array([g["forward"].iloc[0] for _, g in groups])
    return SSVISurface(float(spot), maturities, thetas, forwards, float(rho), float(eta), float(gamma))
