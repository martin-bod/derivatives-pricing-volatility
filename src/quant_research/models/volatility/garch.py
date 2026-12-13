"""GARCH(1,1) and GJR-GARCH(1,1) estimated by maximum likelihood.

    r_t = mu + e_t,   e_t = sigma_t z_t
    sigma^2_t = omega + (alpha + gamma 1{e_{t-1} < 0}) e^2_{t-1} + beta sigma^2_{t-1}

z_t is standard normal or a unit-variance Student-t. Returns are handled in
percent internally, which keeps the optimization well scaled.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import expit, gammaln, logit

TRADING_DAYS = 252


def conditional_variance(residuals, omega, alpha, gamma, beta, initial):
    """sigma^2_t for t = 0..n; the last value is the one-step-ahead forecast."""
    squared = np.asarray(residuals, dtype=float) ** 2
    shock = omega + (alpha + gamma * (np.asarray(residuals) < 0)) * squared
    filtered, _ = lfilter([1.0], [1.0, -beta], shock, zi=[beta * initial])
    return np.concatenate([[initial], filtered])


def _log_density(residuals, variance, nu):
    if nu is None:
        return -0.5 * (np.log(2.0 * np.pi * variance) + residuals**2 / variance)
    return (gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * np.log(np.pi * (nu - 2.0) * variance)
            - 0.5 * (nu + 1.0) * np.log1p(residuals**2 / ((nu - 2.0) * variance)))


@dataclass(frozen=True)
class GarchResult:
    mu: float
    omega: float
    alpha: float
    gamma: float
    beta: float
    nu: float | None
    log_likelihood: float
    n_observations: int
    variance: np.ndarray  # percent^2 per day, length n + 1

    @property
    def persistence(self):
        return self.alpha + 0.5 * self.gamma + self.beta

    @property
    def half_life(self):
        """Days for a volatility shock to lose half of its effect."""
        return np.log(0.5) / np.log(self.persistence)

    @property
    def long_run_volatility(self):
        return np.sqrt(TRADING_DAYS * self.omega / (1.0 - self.persistence)) / 100.0

    @property
    def volatility(self):
        """In-sample conditional volatility, annualized decimals."""
        return np.sqrt(TRADING_DAYS * self.variance[:-1]) / 100.0

    @property
    def n_parameters(self):
        return 4 + (self.gamma != 0.0) + (self.nu is not None)

    @property
    def bic(self):
        return self.n_parameters * np.log(self.n_observations) - 2.0 * self.log_likelihood

    def forecast(self, horizon):
        """Annualized average volatility over the next 1..horizon days.

        This is what is comparable to an implied volatility of that maturity
        (up to the variance risk premium).
        """
        long_run = self.omega / (1.0 - self.persistence)
        daily = long_run + self.persistence ** np.arange(horizon) * (self.variance[-1] - long_run)
        average = np.cumsum(daily) / np.arange(1, horizon + 1)
        return np.sqrt(TRADING_DAYS * average) / 100.0

    def filter(self, returns):
        """One-step-ahead volatility on new returns, parameters unchanged."""
        residuals = 100.0 * np.asarray(returns, dtype=float) - self.mu
        variance = conditional_variance(residuals, self.omega, self.alpha, self.gamma, self.beta,
                                        self.omega / (1.0 - self.persistence))
        return np.sqrt(TRADING_DAYS * variance[:-1]) / 100.0

    def parameters(self):
        values = dict(mu=self.mu, omega=self.omega, alpha=self.alpha, gamma=self.gamma, beta=self.beta,
                      nu=np.nan if self.nu is None else self.nu, persistence=self.persistence,
                      half_life_days=self.half_life, long_run_vol=self.long_run_volatility,
                      log_likelihood=self.log_likelihood, bic=self.bic)
        return pd.Series(values)


def fit_garch(returns, asymmetric=True, distribution="student") -> GarchResult:
    """Fit by maximum likelihood. ``returns`` are daily log-returns in decimals.

    The search runs on unconstrained parameters that map to positive
    coefficients and to a persistence below one.
    """
    if distribution not in {"normal", "student"}:
        raise ValueError("distribution must be 'normal' or 'student'.")
    r = 100.0 * np.asarray(returns, dtype=float)
    if r.ndim != 1 or r.size < 250 or not np.all(np.isfinite(r)):
        raise ValueError("returns must be a 1-D array of at least 250 finite values.")
    sample_variance = r.var()
    student = distribution == "student"

    def unpack(x):
        persistence = 0.9999 * expit(x[2])
        weights = np.exp(np.array([x[3], x[4] if asymmetric else -np.inf, 0.0]))
        a, g, b = persistence * weights / weights.sum()
        nu = 2.05 + np.exp(x[-1]) if student else None
        return x[0], np.exp(x[1]) * (1.0 - persistence), a, 2.0 * g, b, nu

    def objective(x):
        mu, omega, alpha, gamma, beta, nu = unpack(x)
        residuals = r - mu
        variance = conditional_variance(residuals, omega, alpha, gamma, beta, sample_variance)[:-1]
        value = -np.sum(_log_density(residuals, variance, nu))
        return value / r.size if np.isfinite(value) else 1e6

    best = None
    for alpha, persistence in ((0.05, 0.98), (0.12, 0.95), (0.15, 0.85)):
        start = [r.mean(), np.log(sample_variance), logit(persistence), np.log(alpha / persistence)]
        if asymmetric:
            start.append(np.log(alpha / persistence))
        if student:
            start.append(np.log(5.0))
        bounds = [(None, None), (np.log(sample_variance) - 4, np.log(sample_variance) + 4),
                  (-5, 9)] + [(-12, 3)] * (1 + asymmetric) + [(-3, 5)] * student
        result = minimize(objective, start, method="L-BFGS-B", bounds=bounds)
        if best is None or result.fun < best.fun:
            best = result
    mu, omega, alpha, gamma, beta, nu = (None if v is None else float(v) for v in unpack(best.x))
    variance = conditional_variance(r - mu, omega, alpha, gamma, beta, sample_variance)
    return GarchResult(mu, omega, alpha, gamma, beta, nu, float(-best.fun * r.size), r.size, variance)


def ewma_volatility(returns, decay=0.94):
    """RiskMetrics one-step-ahead volatility, annualized decimals."""
    r = np.asarray(returns, dtype=float)
    variance = conditional_variance(r, 0.0, 1.0 - decay, 0.0, decay, np.mean(r[:20] ** 2))
    return np.sqrt(TRADING_DAYS * variance[:-1])


def qlike(returns, volatility):
    """QLIKE loss of annualized volatility forecasts: lower is better.

    Unlike the squared error, it ranks forecasts correctly even though the
    squared daily return is a very noisy proxy of the true variance.
    """
    variance = np.asarray(volatility) ** 2 / TRADING_DAYS
    return float(np.mean(np.log(variance) + np.asarray(returns) ** 2 / variance))
