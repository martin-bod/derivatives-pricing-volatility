
import numpy as np
import pytest

from quant_research.pricing.vanilla.black_scholes import (
    black_scholes_price,
)

from quant_research.pricing.vanilla.greeks import (
    black_scholes_delta,
    black_scholes_gamma,
    black_scholes_vega,
    black_scholes_theta,
    black_scholes_rho,
    black_scholes_greeks,
    black_scholes_second_order_greeks,
)


# ---------------------------------------------------------------------
# Common parameters
# ---------------------------------------------------------------------

@pytest.fixture
def params():
    return {
        "spot": 100.0,
        "strike": 100.0,
        "maturity": 1.0,
        "risk_free_rate": 0.05,
        "volatility": 0.20,
        "dividend_yield": 0.02,
    }


# ---------------------------------------------------------------------
# Basic Greek calculations
# ---------------------------------------------------------------------

@pytest.mark.parametrize("option_type", ["call", "put"])
def test_all_greeks_are_finite(params, option_type):
    """Verify that all five Greeks are finite."""

    greeks = black_scholes_greeks(
        **params,
        option_type=option_type,
    )

    assert set(greeks) == {
        "delta",
        "gamma",
        "vega",
        "theta",
        "rho",
    }

    assert all(np.isfinite(value) for value in greeks.values())


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_gamma_is_positive(params, option_type):
    """Gamma must be positive for standard European options."""

    gamma = black_scholes_gamma(
        **params,
        option_type=option_type,
    )

    assert gamma > 0.0


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_vega_is_positive(params, option_type):
    """Vega must be positive for standard European options."""

    vega = black_scholes_vega(
        **params,
        option_type=option_type,
    )

    assert vega > 0.0


def test_call_delta_is_positive(params):
    """Call Delta must be positive."""

    assert black_scholes_delta(**params, option_type="call") > 0.0


def test_put_delta_is_negative(params):
    """Put Delta must be negative."""

    assert black_scholes_delta(**params, option_type="put") < 0.0


# ---------------------------------------------------------------------
# Call-put Greek relationships
# ---------------------------------------------------------------------

def test_call_put_delta_relationship(params):
    """Call Delta minus Put Delta equals exp(-qT)."""

    call_delta = black_scholes_delta(**params, option_type="call")
    put_delta = black_scholes_delta(**params, option_type="put")

    expected = np.exp(
        -params["dividend_yield"] * params["maturity"]
    )

    assert np.isclose(call_delta - put_delta, expected)


def test_call_put_gamma_relationship(params):
    """Call and Put Gamma must be identical."""

    call_gamma = black_scholes_gamma(**params, option_type="call")
    put_gamma = black_scholes_gamma(**params, option_type="put")

    assert np.isclose(call_gamma, put_gamma)


def test_call_put_vega_relationship(params):
    """Call and Put Vega must be identical."""

    call_vega = black_scholes_vega(**params, option_type="call")
    put_vega = black_scholes_vega(**params, option_type="put")

    assert np.isclose(call_vega, put_vega)


def test_call_put_rho_relationship(params):
    """Verify the relationship between Call and Put Rho."""

    call_rho = black_scholes_rho(**params, option_type="call")
    put_rho = black_scholes_rho(**params, option_type="put")

    expected = (
        params["strike"]
        * params["maturity"]
        * np.exp(-params["risk_free_rate"] * params["maturity"])
    )

    assert np.isclose(call_rho - put_rho, expected)


# ---------------------------------------------------------------------
# Finite difference validation
# ---------------------------------------------------------------------

@pytest.mark.parametrize("option_type", ["call", "put"])
def test_delta_against_finite_difference(params, option_type):
    """Compare analytical Delta with numerical Delta."""

    h = 1e-4
    spot = params["spot"]

    price_up = black_scholes_price(
        **{**params, "spot": spot + h},
        option_type=option_type,
    )

    price_down = black_scholes_price(
        **{**params, "spot": spot - h},
        option_type=option_type,
    )

    numerical_delta = (price_up - price_down) / (2.0 * h)

    analytical_delta = black_scholes_delta(
        **params,
        option_type=option_type,
    )

    assert analytical_delta == pytest.approx(
        numerical_delta,
        rel=1e-6,
        abs=1e-7,
    )


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_gamma_against_finite_difference(params, option_type):
    """Compare analytical Gamma with numerical Gamma."""

    h = 1e-3
    spot = params["spot"]

    price_up = black_scholes_price(
        **{**params, "spot": spot + h},
        option_type=option_type,
    )

    price_mid = black_scholes_price(
        **params,
        option_type=option_type,
    )

    price_down = black_scholes_price(
        **{**params, "spot": spot - h},
        option_type=option_type,
    )

    numerical_gamma = (
        price_up - 2.0 * price_mid + price_down
    ) / h**2

    analytical_gamma = black_scholes_gamma(
        **params,
        option_type=option_type,
    )

    assert analytical_gamma == pytest.approx(
        numerical_gamma,
        rel=1e-5,
        abs=1e-7,
    )


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_vega_against_finite_difference(params, option_type):
    """Compare analytical Vega with numerical Vega."""

    h = 1e-5
    volatility = params["volatility"]

    price_up = black_scholes_price(
        **{**params, "volatility": volatility + h},
        option_type=option_type,
    )

    price_down = black_scholes_price(
        **{**params, "volatility": volatility - h},
        option_type=option_type,
    )

    numerical_vega = (price_up - price_down) / (2.0 * h)

    analytical_vega = black_scholes_vega(
        **params,
        option_type=option_type,
    )

    assert analytical_vega == pytest.approx(
        numerical_vega,
        rel=1e-6,
        abs=1e-7,
    )


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_theta_against_finite_difference(params, option_type):
    """Compare analytical calendar Theta with numerical Theta."""

    h = 1e-5
    maturity = params["maturity"]

    price_shorter = black_scholes_price(
        **{**params, "maturity": maturity - h},
        option_type=option_type,
    )

    price_longer = black_scholes_price(
        **{**params, "maturity": maturity + h},
        option_type=option_type,
    )

    numerical_theta = (
        price_shorter - price_longer
    ) / (2.0 * h)

    analytical_theta = black_scholes_theta(
        **params,
        option_type=option_type,
    )

    assert analytical_theta == pytest.approx(
        numerical_theta,
        rel=1e-6,
        abs=1e-7,
    )


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_rho_against_finite_difference(params, option_type):
    """Compare analytical Rho with numerical Rho."""

    h = 1e-5
    rate = params["risk_free_rate"]

    price_up = black_scholes_price(
        **{**params, "risk_free_rate": rate + h},
        option_type=option_type,
    )

    price_down = black_scholes_price(
        **{**params, "risk_free_rate": rate - h},
        option_type=option_type,
    )

    numerical_rho = (price_up - price_down) / (2.0 * h)

    analytical_rho = black_scholes_rho(
        **params,
        option_type=option_type,
    )

    assert analytical_rho == pytest.approx(
        numerical_rho,
        rel=1e-6,
        abs=1e-7,
    )


# ---------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "parameter",
    ["spot", "strike", "maturity", "risk_free_rate",
     "volatility", "dividend_yield"],
)
@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_inputs_raise_error(params, parameter, value):
    """Non-finite numerical inputs must be rejected."""

    params[parameter] = value

    with pytest.raises(ValueError):
        black_scholes_greeks(**params)


@pytest.mark.parametrize("maturity", [0.0, -1.0])
def test_invalid_maturity(params, maturity):
    """Greeks require strictly positive maturity."""

    params["maturity"] = maturity

    with pytest.raises(ValueError, match="Maturity must be strictly positive"):
        black_scholes_greeks(**params)


@pytest.mark.parametrize("volatility", [0.0, -0.20])
def test_invalid_volatility(params, volatility):
    """Greeks require strictly positive volatility."""

    params["volatility"] = volatility

    with pytest.raises(ValueError, match="Volatility must be strictly positive"):
        black_scholes_greeks(**params)


def test_invalid_option_type(params):
    """Invalid option types must be rejected."""

    with pytest.raises(ValueError, match="Option type must be"):
        black_scholes_greeks(**params, option_type="invalid")


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("strike", [80.0, 100.0, 130.0])
def test_second_order_greeks_match_finite_differences(params, option_type, strike):
    """Vanna, Volga and Charm are derivatives of Delta and Vega."""

    params.update(strike=strike, dividend_yield=0.03)
    second = black_scholes_second_order_greeks(**params, option_type=option_type)

    def slope(greek, name, step):
        up, down = (
            black_scholes_greeks(
                **{**params, name: params[name] + sign * step},
                option_type=option_type,
            )[greek]
            for sign in (1, -1)
        )
        return (up - down) / (2 * step)

    assert second["vanna"] == pytest.approx(slope("delta", "volatility", 1e-4), abs=1e-5)
    assert second["vanna"] == pytest.approx(slope("vega", "spot", 1e-2), abs=1e-5)
    assert second["volga"] == pytest.approx(slope("vega", "volatility", 1e-4), abs=1e-3)
    # Time elapsed reduces the maturity.
    assert second["charm"] == pytest.approx(-slope("delta", "maturity", 1e-4), abs=1e-5)


def test_second_order_greeks_validate_inputs(params):
    """Invalid inputs are rejected like for the first-order Greeks."""

    with pytest.raises(ValueError, match="Option type must be"):
        black_scholes_second_order_greeks(**params, option_type="invalid")
