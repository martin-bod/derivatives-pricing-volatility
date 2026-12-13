import itertools

import numpy as np
import pytest

from quant_research.pricing.digital_models import (
    PAYOFF_TYPES,
    digital_greeks,
    digital_price,
    digital_skew_price,
    digital_spread_price,
)
from quant_research.pricing.vanilla.black_scholes import black_scholes_price

MARKET = dict(spot=100.0, strike=105.0, maturity=0.75, risk_free_rate=0.04,
              volatility=0.20, dividend_yield=0.01)


def test_put_call_parities():
    cash = sum(digital_price(**MARKET, payout=10.0, option_type=o) for o in ("call", "put"))
    assert cash == pytest.approx(10.0 * np.exp(-0.04 * 0.75))
    asset = sum(digital_price(**MARKET, option_type=o, payoff_type="asset-or-nothing") for o in ("call", "put"))
    assert asset == pytest.approx(100.0 * np.exp(-0.01 * 0.75))


def test_vanilla_is_asset_minus_strike_cash():
    asset = digital_price(**MARKET, payoff_type="asset-or-nothing")
    cash = digital_price(**MARKET, payout=105.0)
    assert asset - cash == pytest.approx(black_scholes_price(**MARKET, option_type="call"))


@pytest.mark.parametrize("option_type,payoff_type", list(itertools.product(("call", "put"), PAYOFF_TYPES)))
@pytest.mark.parametrize("spot", [85.0, 100.0, 105.0, 120.0])
def test_greeks_match_finite_differences(option_type, payoff_type, spot):
    base = dict(MARKET, spot=spot, payout=10.0, option_type=option_type, payoff_type=payoff_type)
    g = digital_greeks(**base)

    def slope(name, h):
        return (digital_price(**{**base, name: base[name] + h})
                - digital_price(**{**base, name: base[name] - h})) / (2 * h)

    assert g["delta"] == pytest.approx(slope("spot", 1e-3), rel=1e-5, abs=1e-7)
    assert g["vega"] == pytest.approx(slope("volatility", 1e-5), rel=1e-5, abs=1e-5)
    assert g["rho"] == pytest.approx(slope("risk_free_rate", 1e-5), rel=1e-5, abs=1e-5)
    assert g["theta"] == pytest.approx(-slope("maturity", 1e-5), rel=1e-5, abs=1e-5)
    h = 1e-2
    second = (digital_price(**{**base, "spot": spot + h}) - 2 * g["price"]
              + digital_price(**{**base, "spot": spot - h})) / h**2
    assert g["gamma"] == pytest.approx(second, rel=1e-4, abs=1e-7)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("skew", [0.0, -0.15])
def test_narrow_spread_converges_to_digital(option_type, skew):
    spread = digital_spread_price(**MARKET, payout=10.0, option_type=option_type, width=0.05, skew=skew)
    exact = digital_skew_price(**MARKET, payout=10.0, option_type=option_type, skew=skew)
    assert spread == pytest.approx(exact, abs=1e-4)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_conservative_spread_costs_more(option_type):
    args = dict(MARKET, payout=10.0, option_type=option_type)
    assert digital_spread_price(**args, width=2.0, placement="conservative") > digital_price(**args)


def test_negative_skew_raises_the_call_and_lowers_the_put():
    flat = {o: digital_price(**MARKET, option_type=o) for o in ("call", "put")}
    skewed = {o: digital_skew_price(**MARKET, option_type=o, skew=-0.15) for o in ("call", "put")}
    assert skewed["call"] > flat["call"] and skewed["put"] < flat["put"]
    assert sum(skewed.values()) == pytest.approx(sum(flat.values()))
