"""SABR smile (Hagan et al. 2002, lognormal expansion), one maturity at a time.

    dF = alpha F^beta dW,   d alpha = nu alpha dZ,   d<W, Z> = rho dt
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


def sabr_implied_vol(forward, strike, maturity, alpha, beta, rho, nu):
    """Hagan's approximation. Accurate for small nu^2 T and strikes near F."""
    if alpha <= 0 or nu < 0 or not -1 < rho < 1 or not 0 <= beta <= 1:
        raise ValueError("SABR requires alpha > 0, nu >= 0, |rho| < 1 and 0 <= beta <= 1.")
    strike = np.asarray(strike, dtype=float)
    log_fk = np.log(forward / strike)
    one_b = 1.0 - beta
    fk = (forward * strike) ** (0.5 * one_b)
    z = nu / alpha * fk * log_fk
    chi = np.log((np.sqrt(1.0 - 2.0 * rho * z + z**2) + z - rho) / (1.0 - rho))
    small = np.abs(z) < 1e-6
    ratio = np.where(small, 1.0 - 0.5 * rho * z, z / np.where(small, 1.0, chi))
    denominator = fk * (1.0 + one_b**2 / 24.0 * log_fk**2 + one_b**4 / 1920.0 * log_fk**4)
    correction = 1.0 + maturity * (one_b**2 * alpha**2 / (24.0 * fk**2)
                                   + 0.25 * rho * beta * nu * alpha / fk
                                   + (2.0 - 3.0 * rho**2) * nu**2 / 24.0)
    vol = alpha / denominator * ratio * correction
    return float(vol) if vol.ndim == 0 else vol


@dataclass(frozen=True)
class SabrFit:
    maturity: float
    forward: float
    alpha: float
    beta: float
    rho: float
    nu: float
    rmse: float

    def implied_vol(self, strike):
        return sabr_implied_vol(self.forward, strike, self.maturity, self.alpha, self.beta, self.rho, self.nu)


def calibrate_sabr(forward, strikes, maturity, vols, beta=1.0) -> SabrFit:
    """Least squares on implied volatilities. ``beta`` is fixed by the user.

    beta and rho both tilt the smile, so a single smile cannot identify them
    together: beta is a choice (here 1, usual for equities), not an output.
    """
    strikes, vols = np.asarray(strikes, dtype=float), np.asarray(vols, dtype=float)
    if strikes.size < 4:
        raise ValueError("At least four quotes are required.")
    scale = forward ** (1.0 - beta)
    atm = vols[np.abs(strikes - forward).argmin()]

    def residuals(x):
        return sabr_implied_vol(forward, strikes, maturity, x[0] * scale, beta, x[1], x[2]) - vols

    fits = [least_squares(residuals, [atm, rho, nu], bounds=([1e-3, -0.999, 1e-3], [5.0, 0.999, 20.0]), x_scale=[0.1, 0.5, 1.0])
            for rho in (-0.7, 0.0) for nu in (0.5, 2.0)]
    best = min(fits, key=lambda fit: fit.cost)
    return SabrFit(float(maturity), float(forward), float(best.x[0] * scale), float(beta), float(best.x[1]),
                   float(best.x[2]), float(np.sqrt(np.mean(best.fun**2))))
