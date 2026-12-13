"""Black-Scholes and Merton estimated on past daily returns.

This is the real-world counterpart of ``fourier.calibrate``, which reads the same
parameters in option prices. The two differ by the risk premia.

Heston and Bates are not estimated here: their variance is not observable in the
returns, which requires a filter rather than a plain likelihood.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp

from quant_research.models.volatility.fourier import Merton

DT = 1.0 / 252.0
_MAX_JUMPS = 8  # per day


def _log_components(returns, drift, volatility, intensity, jump_mean, jump_volatility):
    """log P(n jumps) + log density of the return given n jumps; shape (n, days)."""
    n = np.arange(_MAX_JUMPS + 1)[:, None]
    variance = volatility**2 * DT + n * jump_volatility**2
    log_poisson = -intensity * DT + n * np.log(intensity * DT) - gammaln(n + 1.0)
    gap = returns - drift * DT - n * jump_mean
    return log_poisson - 0.5 * (np.log(2.0 * np.pi * variance) + gap**2 / variance)


@dataclass(frozen=True)
class HistoricalMerton:
    """``drift`` is the annual log-drift of the diffusion, jumps excluded."""

    drift: float
    model: Merton
    log_likelihood: float
    n_observations: int

    n_parameters = 5

    @property
    def total_volatility(self):
        return float(np.sqrt(self.model.mean_variance(1.0)))

    @property
    def jump_variance_share(self):
        return 1.0 - self.model.volatility**2 / self.total_volatility**2

    def log_density(self, returns):
        return logsumexp(_log_components(np.asarray(returns), self.drift, *self.model.parameters()), axis=0)

    def jump_probability(self, returns):
        """Probability that each day contained at least one jump, given its return."""
        logs = _log_components(np.asarray(returns), self.drift, *self.model.parameters())
        return 1.0 - np.exp(logs[0] - logsumexp(logs, axis=0))


def fit_merton(returns) -> HistoricalMerton:
    """Maximum likelihood on daily log-returns (decimals).

    Returns are treated as independent: volatility clustering is ignored, so part
    of what is called a jump here may be a period of high volatility.
    """
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or r.size < 250 or not np.all(np.isfinite(r)):
        raise ValueError("returns must be a 1-D array of at least 250 finite values.")
    daily = r.std()
    annual = daily / np.sqrt(DT)

    def unpack(x):
        return x[0] * annual, np.exp(x[1]) * annual, np.exp(x[2]), x[3] * daily, np.exp(x[4]) * daily

    def objective(x):
        return -np.mean(logsumexp(_log_components(r, *unpack(x)), axis=0))

    bounds = [(-10, 10), (np.log(0.1), np.log(1.2)), (np.log(0.05), np.log(200.0)), (-8, 8), (np.log(0.2), np.log(15.0))]
    fits = [minimize(objective, [r.mean() / DT / annual, np.log(0.75), np.log(intensity), 0.0, np.log(size)],
                     method="L-BFGS-B", bounds=bounds)
            for intensity, size in ((3.0, 4.0), (15.0, 2.0), (60.0, 1.2))]
    best = min(fits, key=lambda fit: fit.fun)
    drift, *parameters = (float(v) for v in unpack(best.x))
    return HistoricalMerton(drift, Merton(*parameters), float(-best.fun * r.size), r.size)


def normal_log_likelihood(returns):
    """Maximized log-likelihood of Black-Scholes (2 parameters: mean, volatility)."""
    r = np.asarray(returns, dtype=float)
    return float(-0.5 * r.size * (np.log(2.0 * np.pi * r.var()) + 1.0))


def bic(log_likelihood, n_parameters, n_observations):
    """Lower is better."""
    return n_parameters * np.log(n_observations) - 2.0 * log_likelihood
