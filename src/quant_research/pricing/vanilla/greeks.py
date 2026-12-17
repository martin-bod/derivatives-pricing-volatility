
import numpy as np
from scipy.stats import norm


def _calculate_greeks(
    spot: float,
    strike: float,
    maturity: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
    option_type: str = "call",
) -> dict[str, float]:
    """
    Calculate analytical Black-Scholes-Merton Greeks.

    All Greeks are calculated for a European option with
    continuous dividend yield.

    Conventions
    -----------
    Vega : price change for a volatility change of 1.00.
    Rho : price change for an interest rate change of 1.00.
    Theta : calendar time decay per year.
    """

    # Validate numerical inputs
    parameters = {
        "spot": spot,
        "strike": strike,
        "maturity": maturity,
        "risk_free_rate": risk_free_rate,
        "volatility": volatility,
        "dividend_yield": dividend_yield,
    }

    for name, value in parameters.items():
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number.")

    # Validate economic constraints
    if spot <= 0:
        raise ValueError("Spot price must be strictly positive.")

    if strike <= 0:
        raise ValueError("Strike price must be strictly positive.")

    if maturity <= 0:
        raise ValueError("Maturity must be strictly positive to calculate Greeks.")

    if volatility <= 0:
        raise ValueError("Volatility must be strictly positive to calculate Greeks.")

    # Validate option type
    if not isinstance(option_type, str):
        raise ValueError("Option type must be 'call' or 'put'.")

    option_type = option_type.lower()

    if option_type not in {"call", "put"}:
        raise ValueError("Option type must be 'call' or 'put'.")

    # Black-Scholes-Merton parameters
    sqrt_t = np.sqrt(maturity)

    d1 = (
        np.log(spot / strike)
        + (
            risk_free_rate
            - dividend_yield
            + 0.5 * volatility**2
        ) * maturity
    ) / (volatility * sqrt_t)

    d2 = d1 - volatility * sqrt_t

    # Discount factors
    discount_spot = np.exp(-dividend_yield * maturity)
    discount_strike = np.exp(-risk_free_rate * maturity)

    discounted_spot = spot * discount_spot
    discounted_strike = strike * discount_strike

    # Probability density
    pdf_d1 = norm.pdf(d1)

    # Common Greeks
    gamma = discount_spot * pdf_d1 / (
        spot * volatility * sqrt_t
    )

    vega = discounted_spot * pdf_d1 * sqrt_t

    # Call and put Greeks
    if option_type == "call":

        delta = discount_spot * norm.cdf(d1)

        theta = (
            -discounted_spot * pdf_d1 * volatility / (2.0 * sqrt_t)
            - risk_free_rate * discounted_strike * norm.cdf(d2)
            + dividend_yield * discounted_spot * norm.cdf(d1)
        )

        rho = (
            strike * maturity * discount_strike * norm.cdf(d2)
        )

    else:

        delta = discount_spot * (norm.cdf(d1) - 1.0)

        theta = (
            -discounted_spot * pdf_d1 * volatility / (2.0 * sqrt_t)
            + risk_free_rate * discounted_strike * norm.cdf(-d2)
            - dividend_yield * discounted_spot * norm.cdf(-d1)
        )

        rho = (
            -strike * maturity * discount_strike * norm.cdf(-d2)
        )

    return {
        "delta": float(delta),
        "gamma": float(gamma),
        "vega": float(vega),
        "theta": float(theta),
        "rho": float(rho),
    }


def black_scholes_delta(
    spot: float,
    strike: float,
    maturity: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
    option_type: str = "call",
) -> float:
    """Calculate Black-Scholes-Merton Delta."""

    return _calculate_greeks(
        spot, strike, maturity, risk_free_rate,
        volatility, dividend_yield, option_type
    )["delta"]


def black_scholes_gamma(
    spot: float,
    strike: float,
    maturity: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
    option_type: str = "call",
) -> float:
    """Calculate Black-Scholes-Merton Gamma."""

    return _calculate_greeks(
        spot, strike, maturity, risk_free_rate,
        volatility, dividend_yield, option_type
    )["gamma"]


def black_scholes_vega(
    spot: float,
    strike: float,
    maturity: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
    option_type: str = "call",
) -> float:
    """Calculate Black-Scholes-Merton Vega."""

    return _calculate_greeks(
        spot, strike, maturity, risk_free_rate,
        volatility, dividend_yield, option_type
    )["vega"]


def black_scholes_theta(
    spot: float,
    strike: float,
    maturity: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
    option_type: str = "call",
) -> float:
    """Calculate Black-Scholes-Merton Theta."""

    return _calculate_greeks(
        spot, strike, maturity, risk_free_rate,
        volatility, dividend_yield, option_type
    )["theta"]


def black_scholes_rho(
    spot: float,
    strike: float,
    maturity: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
    option_type: str = "call",
) -> float:
    """Calculate Black-Scholes-Merton Rho."""

    return _calculate_greeks(
        spot, strike, maturity, risk_free_rate,
        volatility, dividend_yield, option_type
    )["rho"]


def black_scholes_greeks(
    spot: float,
    strike: float,
    maturity: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
    option_type: str = "call",
) -> dict[str, float]:
    """
    Calculate all five Black-Scholes-Merton Greeks.

    Returns
    -------
    dict[str, float]
        Dictionary containing Delta, Gamma, Vega, Theta and Rho.
    """

    return _calculate_greeks(
        spot=spot,
        strike=strike,
        maturity=maturity,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        dividend_yield=dividend_yield,
        option_type=option_type,
    )


def black_scholes_second_order_greeks(
    spot: float,
    strike: float,
    maturity: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
    option_type: str = "call",
) -> dict[str, float]:
    """
    Calculate the second-order Black-Scholes-Merton Greeks beyond Gamma.

    Returns
    -------
    dict[str, float]
        Vanna: change in Delta per 1.00 of volatility (also Vega per unit of spot).
        Volga: change in Vega per 1.00 of volatility.
        Charm: change in Delta per calendar year elapsed.
    """

    # The first-order calculation validates the inputs.
    vega = _calculate_greeks(
        spot, strike, maturity, risk_free_rate, volatility, dividend_yield, option_type
    )["vega"]

    carry = risk_free_rate - dividend_yield
    total_vol = volatility * np.sqrt(maturity)
    d1 = (np.log(spot / strike) + (carry + 0.5 * volatility**2) * maturity) / total_vol
    d2 = d1 - total_vol
    sign = 1.0 if option_type.lower() == "call" else -1.0
    discounted_density = np.exp(-dividend_yield * maturity) * norm.pdf(d1)

    charm = (
        sign * dividend_yield * np.exp(-dividend_yield * maturity) * norm.cdf(sign * d1)
        - discounted_density
        * (2.0 * carry * maturity - d2 * total_vol)
        / (2.0 * maturity * total_vol)
    )
    return {
        "vanna": float(-discounted_density * d2 / volatility),
        "volga": float(vega * d1 * d2 / volatility),
        "charm": float(charm),
    }
