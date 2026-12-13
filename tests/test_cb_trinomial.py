
import pytest

from quant_research.pricing.convertible_bonds.trinomial import (
    price_convertible_bond_trinomial,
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
        "steps": 400,
    }


def test_trinomial_returns_expected_components(cb_parameters):
    result = price_convertible_bond_trinomial(**cb_parameters)

    expected_keys = {
        "convertible_bond_value",
        "cash_component_value",
        "equity_component_value",
        "conversion_value",
        "conversion_price",
        "conversion_ratio",
        "up_probability",
        "tree_steps",
    }

    assert expected_keys.issubset(result.keys())


def test_cb_decomposition(cb_parameters):
    result = price_convertible_bond_trinomial(**cb_parameters)

    assert result["convertible_bond_value"] == pytest.approx(
        result["cash_component_value"]
        + result["equity_component_value"]
    )


def test_conversion_value(cb_parameters):
    result = price_convertible_bond_trinomial(**cb_parameters)

    expected = (
        cb_parameters["spot"]
        * cb_parameters["conversion_ratio"]
    )

    assert result["conversion_value"] == pytest.approx(expected)


def test_conversion_price(cb_parameters):
    result = price_convertible_bond_trinomial(**cb_parameters)

    expected = (
        cb_parameters["face_value"]
        / cb_parameters["conversion_ratio"]
    )

    assert result["conversion_price"] == pytest.approx(expected)


def test_cb_value_is_at_least_conversion_value(cb_parameters):
    result = price_convertible_bond_trinomial(**cb_parameters)

    assert (
        result["convertible_bond_value"]
        >= result["conversion_value"]
    )


def test_risk_neutral_probability_is_valid(cb_parameters):
    result = price_convertible_bond_trinomial(**cb_parameters)

    assert 0.0 <= result["up_probability"] <= 1.0


def test_higher_credit_spread_reduces_cash_component(cb_parameters):
    base = price_convertible_bond_trinomial(**cb_parameters)

    higher_spread_parameters = cb_parameters.copy()
    higher_spread_parameters["credit_spread"] = 0.05

    higher_spread = price_convertible_bond_trinomial(
        **higher_spread_parameters
    )

    assert (
        higher_spread["cash_component_value"]
        < base["cash_component_value"]
    )


def test_higher_volatility_increases_cb_value(cb_parameters):
    base = price_convertible_bond_trinomial(**cb_parameters)

    higher_volatility_parameters = cb_parameters.copy()
    higher_volatility_parameters["volatility"] = 0.35

    higher_volatility = price_convertible_bond_trinomial(
        **higher_volatility_parameters
    )

    assert (
        higher_volatility["convertible_bond_value"]
        > base["convertible_bond_value"]
    )


def test_more_tree_steps_are_accepted(cb_parameters):
    parameters = cb_parameters.copy()
    parameters["steps"] = 800

    result = price_convertible_bond_trinomial(**parameters)

    assert result["tree_steps"] == 800.0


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
        ("steps", 0),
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
        price_convertible_bond_trinomial(**parameters)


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
        price_convertible_bond_trinomial(**parameters)


def test_maturity_does_not_need_to_match_coupon_schedule(
    cb_parameters,
):
    parameters = cb_parameters | {
        "maturity": 1.1,
        "steps": 500,
    }

    result = price_convertible_bond_trinomial(**parameters)

    assert result["convertible_bond_value"] > 0


import pytest

from quant_research.pricing.convertible_bonds.trinomial import (
    price_convertible_bond_trinomial,
)


@pytest.fixture
def cb_parameters():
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
        "steps": 500,
    }


def test_non_integer_coupon_maturity_is_supported(cb_parameters):
    parameters = cb_parameters | {
        "maturity": 1.7,
        "steps": 510,
        "time_to_next_coupon": 0.2,
    }

    result = price_convertible_bond_trinomial(**parameters)

    assert result["convertible_bond_value"] > 0
    assert result["number_of_intermediate_coupons"] == 3


def test_steps_do_not_need_to_be_divisible_by_coupon_periods(
    cb_parameters,
):
    parameters = cb_parameters | {
        "steps": 503,
    }

    result = price_convertible_bond_trinomial(**parameters)

    assert result["convertible_bond_value"] > 0


def test_custom_time_to_next_coupon(cb_parameters):
    parameters = cb_parameters | {
        "time_to_next_coupon": 0.1,
    }

    result = price_convertible_bond_trinomial(**parameters)

    assert result["time_to_next_coupon"] == pytest.approx(0.1)
    assert result["number_of_intermediate_coupons"] == 4


def test_default_time_to_next_coupon(cb_parameters):
    result = price_convertible_bond_trinomial(**cb_parameters)

    assert result["time_to_next_coupon"] == pytest.approx(0.5)
    assert result["number_of_intermediate_coupons"] == 3


def test_maturity_before_next_regular_coupon(cb_parameters):
    parameters = cb_parameters | {
        "maturity": 0.3,
        "steps": 100,
        "time_to_next_coupon": 0.2,
    }

    result = price_convertible_bond_trinomial(**parameters)

    assert result["convertible_bond_value"] > 0
    assert result["number_of_intermediate_coupons"] == 1


def test_next_coupon_at_maturity(cb_parameters):
    parameters = cb_parameters | {
        "maturity": 0.5,
        "steps": 100,
        "time_to_next_coupon": 0.5,
    }

    result = price_convertible_bond_trinomial(**parameters)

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
    cb_parameters,
    time_to_next_coupon,
):
    parameters = cb_parameters | {
        "time_to_next_coupon": time_to_next_coupon,
    }

    with pytest.raises(ValueError):
        price_convertible_bond_trinomial(**parameters)


def test_coupon_dates_mapping_collision_raises_error(cb_parameters):
    parameters = cb_parameters | {
        "maturity": 1.0,
        "steps": 2,
        "time_to_next_coupon": 0.1,
    }

    with pytest.raises(ValueError):
        price_convertible_bond_trinomial(**parameters)
