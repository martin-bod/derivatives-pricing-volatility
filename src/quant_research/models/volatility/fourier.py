"""Black-Scholes, Merton, Heston and Bates priced from characteristic functions.

Every model is a dataclass exposing ``cf(u, T)``, the characteristic function of
ln(S_T / F_T). One Fourier integral then prices all of them (Lewis, 2001):

    C = DF [ F - sqrt(F K) / pi * int_0^inf Re(e^{-iuk} cf(u - i/2)) / (u^2 + 1/4) du ]

The Black-Scholes integral with the same variance is subtracted and its closed
form added back, so the integrand left to integrate is small and smooth.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass, fields, replace

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from quant_research.models.volatility.implied import black_price, implied_volatility

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(256)
_NODES, _WEIGHTS = 0.5 * (_NODES + 1.0), 0.5 * _WEIGHTS  # on (0, 1)


def _jump_exponent(u, intensity, mean, volatility):
    """Compensated lognormal jumps, per unit of time."""
    compensator = np.exp(mean + 0.5 * volatility**2) - 1.0
    return intensity * (np.exp(1j * u * mean - 0.5 * volatility**2 * u**2) - 1.0 - 1j * u * compensator)


def _heston_exponent(u, maturity, v0, kappa, theta, xi, rho):
    """Stable ("little trap") form, continuous for long maturities."""
    b = kappa - rho * xi * 1j * u
    d = np.sqrt(b**2 + xi**2 * (1j * u + u**2))
    g = (b - d) / (b + d)
    decay = np.exp(-d * maturity)
    level = kappa * theta / xi**2 * ((b - d) * maturity - 2.0 * np.log((1.0 - g * decay) / (1.0 - g)))
    return level + v0 * (b - d) / xi**2 * (1.0 - decay) / (1.0 - g * decay)


@dataclass(frozen=True)
class _Model:
    def price(self, forward, strike, maturity, discount=1.0, option_type="call"):
        """European price; ``strike`` may be an array, ``maturity`` is a scalar."""
        strike = np.asarray(strike, dtype=float)
        k = np.log(strike / forward)
        variance = self.mean_variance(maturity)
        # Map (0, 1) to (0, inf); the scale follows the width of the density.
        scale = 3.0 / np.sqrt(variance * maturity)
        u = scale * _NODES / (1.0 - _NODES)
        weights = scale * _WEIGHTS / (1.0 - _NODES) ** 2
        shifted = u - 0.5j
        black_cf = np.exp(-0.5 * variance * maturity * (u**2 + 0.25))
        difference = (self.cf(shifted, maturity) - black_cf) / (u**2 + 0.25) * weights
        integral = np.real(np.exp(-1j * np.multiply.outer(k, u)) @ difference)
        call = (black_price(forward, strike, maturity, np.sqrt(variance))
                - np.sqrt(forward * strike) / np.pi * integral)
        sign = np.asarray(option_type) == "call"
        price = discount * np.maximum(np.where(sign, call, call - forward + strike), 0.0)
        return float(price) if price.ndim == 0 else price

    def implied_vol(self, k, maturity):
        """Implied volatility at log-forward-moneyness ``k`` (from OTM prices)."""
        k = np.asarray(k, dtype=float)
        side = np.where(k >= 0, "call", "put")
        return implied_volatility(self.price(1.0, np.exp(k), maturity, 1.0, side), 1.0, np.exp(k), maturity, 1.0, side)

    def shifted(self, size):
        """Move the volatility level by ``size``; for Heston and Bates, the
        initial and the long-run volatilities together. Jumps do not change."""
        if hasattr(self, "v0"):
            return replace(self, v0=(np.sqrt(self.v0) + size) ** 2, theta=(np.sqrt(self.theta) + size) ** 2)
        return replace(self, volatility=self.volatility + size)

    def parameters(self):
        return pd.Series(dict(zip((f.name for f in fields(self)), astuple(self))))


@dataclass(frozen=True)
class BlackScholes(_Model):
    volatility: float

    BOUNDS = ([0.01], [2.0])
    STARTS = ([0.2],)

    def mean_variance(self, maturity):
        return self.volatility**2

    def cf(self, u, maturity):
        return np.exp(-0.5 * self.volatility**2 * maturity * (1j * u + u**2))


@dataclass(frozen=True)
class Merton(_Model):
    """Diffusion plus normally distributed log-jumps."""

    volatility: float
    jump_intensity: float
    jump_mean: float
    jump_volatility: float

    BOUNDS = ([0.01, 0.0, -0.8, 0.005], [1.0, 10.0, 0.3, 0.6])
    STARTS = ([0.12, 0.5, -0.15, 0.12], [0.1, 2.0, -0.06, 0.06])

    def mean_variance(self, maturity):
        return self.volatility**2 + self.jump_intensity * (self.jump_mean**2 + self.jump_volatility**2)

    def cf(self, u, maturity):
        return np.exp(-0.5 * self.volatility**2 * maturity * (1j * u + u**2)
                      + maturity * _jump_exponent(u, self.jump_intensity, self.jump_mean, self.jump_volatility))


@dataclass(frozen=True)
class Heston(_Model):
    """dv = kappa (theta - v) dt + xi sqrt(v) dZ,  d<W, Z> = rho dt."""

    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float

    BOUNDS = ([1e-4, 0.05, 1e-3, 0.05, -0.99], [1.0, 15.0, 1.0, 5.0, 0.5])
    STARTS = ([0.04, 2.0, 0.06, 0.8, -0.7], [0.03, 6.0, 0.05, 2.0, -0.6])

    def mean_variance(self, maturity):
        x = self.kappa * maturity
        return self.theta + (self.v0 - self.theta) * -np.expm1(-x) / x

    @property
    def feller(self):
        """2 kappa theta / xi^2; below 1 the variance can reach zero."""
        return 2.0 * self.kappa * self.theta / self.xi**2

    def cf(self, u, maturity):
        return np.exp(_heston_exponent(u, maturity, *astuple(self)))


@dataclass(frozen=True)
class Bates(_Model):
    """Heston variance plus Merton jumps."""

    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float
    jump_intensity: float
    jump_mean: float
    jump_volatility: float

    BOUNDS = (Heston.BOUNDS[0] + [0.0, -0.6, 0.005], Heston.BOUNDS[1] + [5.0, 0.2, 0.4])
    STARTS = ([0.03, 2.0, 0.05, 0.6, -0.7, 0.3, -0.1, 0.1], [0.02, 4.0, 0.04, 1.0, -0.7, 1.0, -0.05, 0.05])

    def mean_variance(self, maturity):
        x = self.kappa * maturity
        return (self.theta + (self.v0 - self.theta) * -np.expm1(-x) / x
                + self.jump_intensity * (self.jump_mean**2 + self.jump_volatility**2))

    def cf(self, u, maturity):
        heston = _heston_exponent(u, maturity, self.v0, self.kappa, self.theta, self.xi, self.rho)
        return np.exp(heston + maturity * _jump_exponent(u, self.jump_intensity, self.jump_mean, self.jump_volatility))


MODELS = {"Black-Scholes": BlackScholes, "Merton": Merton, "Heston": Heston, "Bates": Bates}


def calibrate(model_class, quotes: pd.DataFrame):
    """Fit one parameter set to every maturity of ``quotes`` (see build_smiles).

    Residuals are price errors divided by market vega, i.e. volatility errors to
    first order, without inverting Black at each iteration. Each maturity has the
    same total weight. Returns the fitted model.
    """
    groups = [g for _, g in quotes.groupby("maturity")]
    data = [(g["forward"].iloc[0], g["strike"].to_numpy(), g["maturity"].iloc[0], g["discount"].iloc[0],
             g["option_type"].to_numpy(), g["mid"].to_numpy(),
             1.0 / (np.maximum(g["vega"].to_numpy(), 0.02 * g["vega"].max()) * np.sqrt(len(g)))) for g in groups]

    def residuals(x):
        model = model_class(*x)
        return np.concatenate([(model.price(f, k, t, df, side) - mid) * weight
                               for f, k, t, df, side, mid, weight in data])

    low, high = (np.array(b) for b in model_class.BOUNDS)
    fits = [least_squares(residuals, start, bounds=(low, high), x_scale=np.maximum(np.abs(start), 0.05), max_nfev=200)
            for start in model_class.STARTS]
    return model_class(*(float(v) for v in min(fits, key=lambda fit: fit.cost).x))


def fit_errors(model, quotes: pd.DataFrame) -> pd.DataFrame:
    """Add ``model_iv`` and ``error`` (model minus market) to the quotes."""
    out = quotes.copy()
    out["model_iv"] = np.nan
    for maturity, group in quotes.groupby("maturity"):
        out.loc[group.index, "model_iv"] = model.implied_vol(group["k"].to_numpy(), maturity)
    out["error"] = out["model_iv"] - out["iv"]
    return out
