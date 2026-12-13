"""Volatility models.

Shared conventions: ``k = ln(K / F_T)`` is the log-forward-moneyness, maturities
are in years, volatilities are annualized decimals, ``w = sigma_imp^2 T`` is the
total implied variance. Models are written on the forward, so rates and dividends
only enter through the forward and the discount factor of each maturity.
"""
