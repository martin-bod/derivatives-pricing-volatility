from dataclasses import replace

import numpy as np
import pytest

from quant_research.pricing.autocallable_models import (
    Note, athena, fair_coupon, note_mc, note_pde, phoenix, reverse_convertible,
    reverse_convertible_bs,
)
from quant_research.pricing.barrier_models import LocalVolSurface
from quant_research.pricing.digital_models import digital_price
from quant_research.pricing.vanilla.black_scholes import black_scholes_price
from quant_research.pricing.vanilla.greeks import black_scholes_greeks

MARKET = dict(risk_free_rate=0.03, volatility=0.22, dividend_yield=0.02, issuer_spread=0.01)
SURFACE = LocalVolSurface(1.0, 0.03, 0.02, 0.22, -0.15)
PRODUCTS = {
    "athena": athena(5, 0.08),
    "athena-step-down": athena(5, 0.08, step_down=0.05, monitoring="continuous"),
    "phoenix-memory": phoenix(3, 0.08),
    "phoenix-no-memory": phoenix(3, 0.08, memory=False, monitoring="continuous"),
}


@pytest.mark.parametrize("barrier,monitoring", [(1.0, "maturity"), (0.7, "maturity"), (0.7, "continuous")])
@pytest.mark.parametrize("spot", [0.75, 1.0, 1.2])
def test_reverse_convertible_is_bond_minus_put(barrier, monitoring, spot):
    note = reverse_convertible(1, 0.08, barrier, monitoring)
    exact = reverse_convertible_bs(note, spot=spot, **MARKET)["price"]
    assert note_pde(note, spot=spot, **MARKET) == pytest.approx(exact, abs=5e-5)
    mc = note_mc(note, spot=spot, **MARKET)
    assert abs(mc["price"] - exact) < 4 * mc["standard_error"]


@pytest.mark.parametrize("name", PRODUCTS)
@pytest.mark.parametrize("surface", [None, SURFACE], ids=["flat", "skew"])
@pytest.mark.parametrize("spot", [0.8, 1.0])
def test_pde_and_monte_carlo_agree(name, surface, spot):
    note = PRODUCTS[name]
    mc = note_mc(note, spot=spot, surface=surface, n_paths=100_000, steps_per_year=60, **MARKET)
    pde = note_pde(note, spot=spot, surface=surface, **MARKET)
    assert abs(mc["price"] - pde) < 4 * mc["standard_error"] + 2e-4


def test_seasoned_note():
    note = PRODUCTS["phoenix-no-memory"]
    fresh, hit = (note_pde(note, spot=0.9, breached=b, **MARKET) for b in (False, True))
    assert hit < fresh
    mc = note_mc(note, spot=0.9, breached=True, **MARKET)
    assert abs(mc["price"] - hit) < 4 * mc["standard_error"] + 2e-4
    memory = PRODUCTS["phoenix-memory"]
    mc = note_mc(memory, spot=0.9, missed_coupons=3, **MARKET)
    owed = note_pde(memory, spot=0.9, missed_coupons=3, **MARKET)
    assert abs(mc["price"] - owed) < 4 * mc["standard_error"] + 2e-4
    assert owed > note_pde(memory, spot=0.9, **MARKET)


def test_single_date_athena_is_bond_plus_digitals_and_put():
    # Independent decomposition of a one-date note under the skew.
    note = athena(1, 0.10, barrier=0.7)
    m = dict(spot=1.0, maturity=1.0, risk_free_rate=0.03, dividend_yield=0.02)
    vol = lambda k: float(SURFACE.implied_vol(k, 1.0))
    slope = lambda k: (vol(k + 1e-4) - vol(k - 1e-4)) / 2e-4

    def digital(k, side):
        flat = digital_price(strike=k, payout=1.0, option_type=side, volatility=vol(k), **m)
        vega = black_scholes_greeks(strike=k, volatility=vol(k), option_type=side, **m)["vega"]
        return flat + (-1 if side == "call" else 1) * vega * slope(k)

    put = black_scholes_price(strike=0.7, volatility=vol(0.7), option_type="put", **m) + 0.3 * digital(0.7, "put")
    expected = np.exp(-0.01) * (np.exp(-0.03) + 0.10 * digital(1.0, "call") - put)
    assert note_pde(note, surface=SURFACE, **MARKET) == pytest.approx(expected, abs=2e-4)


@pytest.mark.parametrize("surface", [None, SURFACE], ids=["flat", "skew"])
@pytest.mark.parametrize("name", PRODUCTS)
def test_greeks_match_repricing(name, surface):
    note, h = PRODUCTS[name], 0.02
    spots = np.array([0.95 - h, 0.95, 0.95 + h])
    v = note_pde(note, spot=spots, surface=surface, **MARKET)
    g = note_pde(note, spot=0.95, surface=surface, greeks=True, **MARKET)
    assert g["price"] == pytest.approx(v[1], abs=1e-12)
    assert g["delta"] == pytest.approx((v[2] - v[0]) / (2 * h), abs=0.02)
    assert g["gamma"] == pytest.approx((v[2] - 2 * v[1] + v[0]) / h**2, abs=0.25)
    assert g["vega"] < 0 and g["credit"] < 0
    if surface is None:
        later = replace(note, times=tuple(np.array(note.times) - 0.02))
        assert g["theta"] == pytest.approx((note_pde(later, spot=0.95, **MARKET) - v[1]) / 0.02, abs=6e-3)


def test_fair_coupon():
    for note in (PRODUCTS["athena"], PRODUCTS["phoenix-memory"], reverse_convertible(1, 0.0, 0.8)):
        coupon = fair_coupon(note, target=0.98, **MARKET)
        assert note_pde(replace(note, coupon=coupon), **MARKET) == pytest.approx(0.98, abs=1e-10)


def test_outcome_statistics_are_consistent():
    note = PRODUCTS["athena"]
    mc = note_mc(note, **MARKET)
    p = mc["call_probability"]
    assert mc["expected_life"] == pytest.approx(np.dot(p, note.times) + (1 - p.sum()) * 5)
    assert mc["loss_probability"] == mc["breach_probability"]
    assert p.sum() + mc["loss_probability"] < 1
    assert mc["average_redemption_if_loss"] < 0.6
    assert mc["total_received"].max() == pytest.approx(1.40)


def test_memory_and_protection_order_prices():
    price = lambda n: note_pde(n, **MARKET)
    assert price(phoenix(3, 0.08)) > price(phoenix(3, 0.08, memory=False))
    assert price(athena(5, 0.08)) > price(athena(5, 0.08, monitoring="continuous"))
    assert price(athena(5, 0.08, barrier=0.5)) > price(athena(5, 0.08, barrier=0.7))


@pytest.mark.parametrize("kwargs", [dict(times=(1, 1)), dict(coupon=-0.1), dict(protection_barrier=1.2),
                                    dict(monitoring="weekly"), dict(coupon_barriers=(0.5,)), dict(times=(0.5, np.nan))])
def test_invalid_term_sheets(kwargs):
    base = dict(times=(0.5, 1.0), coupon=0.01, autocall_triggers=(1, 1), coupon_barriers=(0.7, 0.7), protection_barrier=0.6)
    with pytest.raises(ValueError):
        Note(**{**base, **kwargs})


def test_invalid_schedule_and_market():
    with pytest.raises(ValueError):
        athena(1.3, 0.05)
    with pytest.raises(ValueError):
        athena(2, 0.05, first_call=3)
    with pytest.raises(ValueError):
        note_pde(PRODUCTS["athena"], 0.03, -0.2)
