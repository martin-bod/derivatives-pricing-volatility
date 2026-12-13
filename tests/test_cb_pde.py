
import pytest

from quant_research.pricing.convertible_bonds.pde import (
    price_convertible_bond_pde,
)


@pytest.fixture
def cb_parameters():
    return {
        "spot": 100.0,
        "face_value": 1000.0,
        "coupon_rate": 0.05,
        "maturity": 2.0,
        "risk_free_rate": 0.03,
        "credit_spread": 0.02,
        "volatility": 0.25,
        "conversion_ratio": 10.0,
        "dividend_yield": 0.01,
        "coupon_frequency": 2,
        "space_steps": 200,
        "time_steps": 200,
    }


def test_pde_returns_expected_components(cb_parameters):
    result = price_convertible_bond_pde(**cb_parameters)

    expected_keys = {
        "convertible_bond_value",
        "cash_component_value",
        "equity_component_value",
        "conversion_value",
        "conversion_price",
        "conversion_ratio",
    }

    assert expected_keys.issubset(result.keys())


def test_cb_decomposition(cb_parameters):
    result = price_convertible_bond_pde(**cb_parameters)

    assert result["convertible_bond_value"] == pytest.approx(
        result["cash_component_value"]
        + result["equity_component_value"]
    )


def test_conversion_value(cb_parameters):
    result = price_convertible_bond_pde(**cb_parameters)

    expected = (
        cb_parameters["spot"]
        * cb_parameters["conversion_ratio"]
    )

    assert result["conversion_value"] == pytest.approx(expected)


def test_conversion_price(cb_parameters):
    result = price_convertible_bond_pde(**cb_parameters)

    expected = (
        cb_parameters["face_value"]
        / cb_parameters["conversion_ratio"]
    )

    assert result["conversion_price"] == pytest.approx(expected)


def test_cb_value_is_at_least_conversion_value(cb_parameters):
    result = price_convertible_bond_pde(**cb_parameters)

    # The PDE's projected early-conversion scheme is a discretization
    # approximation: allow a small numerical tolerance rather than an
    # exact floor, unlike the tree models which enforce it by construction.
    assert (
        result["convertible_bond_value"]
        >= result["conversion_value"] - 1.0
    )


def test_higher_credit_spread_reduces_cash_component(cb_parameters):
    base = price_convertible_bond_pde(**cb_parameters)

    higher_spread_parameters = cb_parameters.copy()
    higher_spread_parameters["credit_spread"] = 0.05

    higher_spread = price_convertible_bond_pde(
        **higher_spread_parameters
    )

    assert (
        higher_spread["cash_component_value"]
        < base["cash_component_value"]
    )


def test_higher_volatility_increases_cb_value(cb_parameters):
    base = price_convertible_bond_pde(**cb_parameters)

    higher_volatility_parameters = cb_parameters.copy()
    higher_volatility_parameters["volatility"] = 0.35

    higher_volatility = price_convertible_bond_pde(
        **higher_volatility_parameters
    )

    assert (
        higher_volatility["convertible_bond_value"]
        > base["convertible_bond_value"]
    )


def test_finer_grid_is_accepted(cb_parameters):
    parameters = cb_parameters.copy()
    parameters["space_steps"] = 400
    parameters["time_steps"] = 400

    result = price_convertible_bond_pde(**parameters)

    assert result["convertible_bond_value"] > 0


@pytest.mark.parametrize(
    ("parameter", "invalid_value"),
    [
        ("spot", 0.0),
        ("face_value", 0.0),
        ("coupon_rate", -0.01),
        ("maturity", 0.0),
        ("credit_spread", -0.01),
        ("volatility", 0.0),
        ("conversion_ratio", 0.0),
        ("coupon_frequency", 0),
        ("space_steps", 1),
        ("time_steps", 1),
    ],
)
def test_invalid_parameters_raise_value_error(
    cb_parameters,
    parameter,
    invalid_value,
):
    parameters = cb_parameters.copy()
    parameters[parameter] = invalid_value

    with pytest.raises(ValueError):
        price_convertible_bond_pde(**parameters)


@pytest.mark.parametrize(
    ("parameter", "invalid_value"),
    [
        ("spot", float("nan")),
        ("volatility", float("inf")),
        ("credit_spread", float("-inf")),
    ],
)
def test_non_finite_parameters_raise_value_error(
    cb_parameters,
    parameter,
    invalid_value,
):
    parameters = cb_parameters.copy()
    parameters[parameter] = invalid_value

    with pytest.raises(ValueError):
        price_convertible_bond_pde(**parameters)


def test_maturity_does_not_need_to_match_coupon_schedule(
    cb_parameters,
):
    parameters = cb_parameters | {
        "maturity": 1.1,
        "time_steps": 220,
    }

    result = price_convertible_bond_pde(**parameters)

    assert result["convertible_bond_value"] > 0


@pytest.fixture
def small_cb_parameters():
    return {
        "spot": 100.0,
        "face_value": 100.0,
        "coupon_rate": 0.05,
        "maturity": 2.0,
        "risk_free_rate": 0.03,
        "credit_spread": 0.02,
        "volatility": 0.25,
        "conversion_ratio": 1.0,
        "dividend_yield": 0.0,
        "coupon_frequency": 2,
        "space_steps": 300,
        "time_steps": 300,
    }


def test_non_integer_coupon_maturity_is_supported(small_cb_parameters):
    parameters = small_cb_parameters | {
        "maturity": 1.7,
        "time_steps": 340,
        "time_to_next_coupon": 0.2,
    }

    result = price_convertible_bond_pde(**parameters)

    assert result["convertible_bond_value"] > 0
    assert result["number_of_intermediate_coupons"] == 3


def test_custom_time_to_next_coupon(small_cb_parameters):
    parameters = small_cb_parameters | {
        "time_to_next_coupon": 0.1,
    }

    result = price_convertible_bond_pde(**parameters)

    assert result["time_to_next_coupon"] == pytest.approx(0.1)
    assert result["number_of_intermediate_coupons"] == 4


def test_default_time_to_next_coupon(small_cb_parameters):
    result = price_convertible_bond_pde(**small_cb_parameters)

    assert result["time_to_next_coupon"] == pytest.approx(0.5)
    assert result["number_of_intermediate_coupons"] == 3


def test_maturity_before_next_regular_coupon(small_cb_parameters):
    parameters = small_cb_parameters | {
        "maturity": 0.3,
        "time_steps": 60,
        "time_to_next_coupon": 0.2,
    }

    result = price_convertible_bond_pde(**parameters)

    assert result["convertible_bond_value"] > 0
    assert result["number_of_intermediate_coupons"] == 1


def test_next_coupon_at_maturity(small_cb_parameters):
    parameters = small_cb_parameters | {
        "maturity": 0.5,
        "time_steps": 100,
        "time_to_next_coupon": 0.5,
    }

    result = price_convertible_bond_pde(**parameters)

    assert result["number_of_intermediate_coupons"] == 0
    assert result["convertible_bond_value"] > 0


@pytest.mark.parametrize(
    "time_to_next_coupon",
    [
        0.0,
        -0.1,
        0.6,
    ],
)
def test_invalid_time_to_next_coupon(
    small_cb_parameters,
    time_to_next_coupon,
):
    parameters = small_cb_parameters | {
        "time_to_next_coupon": time_to_next_coupon,
    }

    with pytest.raises(ValueError):
        price_convertible_bond_pde(**parameters)


def test_coupon_dates_mapping_collision_raises_error(small_cb_parameters):
    parameters = small_cb_parameters | {
        "maturity": 1.0,
        "time_steps": 2,
        "time_to_next_coupon": 0.1,
    }

    with pytest.raises(ValueError):
        price_convertible_bond_pde(**parameters)
