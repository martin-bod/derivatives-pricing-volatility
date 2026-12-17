from functools import partial

import numpy as np
import pytest
import QuantLib as ql

from quant_research.models.volatility.fourier import Bates, Heston, Merton
from quant_research.models.volatility.local_vol import SSVISurface
from quant_research.models.volatility.lsv import calibrate_lsv
from quant_research.pricing.autocallable_models import athena, note_mc, note_pde, phoenix, reverse_convertible
from quant_research.pricing.barrier_models import LocalVolSurface
from quant_research.pricing.basket_models import (
    Asset, basket_fair_coupon, basket_note, basket_option, basket_option_bs, basket_sensitivities,
    correlation_matrix,
)
from quant_research.pricing.vanilla.black_scholes import black_scholes_price

RATE = 0.04
TWO = [Asset(0.25, 0.01), Asset(0.35, 0.0, spot=1.05)]
THREE = [*TWO, Asset(0.45, 0.02)]
CORRELATION = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.6], [0.3, 0.6, 1.0]])
SKEWED = [Asset(a.volatility, a.dividend_yield, LocalVolSurface(1.0, RATE, a.dividend_yield, a.volatility, -0.15))
          for a in THREE]


def quantlib_price(basket, option_type, strike, maturity, assets, rho):
    today = ql.Date(15, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    count = ql.Actual365Fixed()
    curve = lambda x: ql.YieldTermStructureHandle(ql.FlatForward(today, x, count))
    processes = [ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(a.spot)), curve(a.dividend_yield), curve(RATE),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), a.volatility, count)))
        for a in assets]
    payoff = ql.PlainVanillaPayoff(ql.Option.Call if option_type == "call" else ql.Option.Put, strike)
    payoff = (ql.MinBasketPayoff if basket == "worst-of" else ql.MaxBasketPayoff)(payoff)
    option = ql.BasketOption(payoff, ql.EuropeanExercise(today + int(round(365 * maturity))))
    option.setPricingEngine(ql.StulzEngine(*processes, rho))
    return option.NPV()


@pytest.mark.parametrize("basket", ["worst-of", "best-of"])
@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("rho", [-0.4, 0.5, 0.95])
def test_closed_form_matches_quantlib(basket, option_type, rho):
    mine = basket_option_bs(basket, option_type, 1.0, 2.0, TWO, rho, RATE)
    assert mine == pytest.approx(quantlib_price(basket, option_type, 1.0, 2.0, TWO, rho), abs=1e-6)


@pytest.mark.parametrize("basket", ["worst-of", "best-of"])
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_monte_carlo_matches_closed_form_on_three_assets(basket, option_type):
    mc = basket_option(basket, option_type, 0.95, 1.5, THREE, CORRELATION, RATE)
    exact = basket_option_bs(basket, option_type, 0.95, 1.5, THREE, CORRELATION, RATE)
    assert abs(mc["price"] - exact) < 4 * mc["standard_error"]


def test_worst_plus_best_is_the_two_vanillas():
    for side in ("call", "put"):
        total = sum(basket_option_bs(b, side, 1.0, 1.0, TWO, 0.4, RATE) for b in ("worst-of", "best-of"))
        vanillas = sum(black_scholes_price(spot=a.spot, strike=1.0, maturity=1.0, risk_free_rate=RATE,
                                           volatility=a.volatility, dividend_yield=a.dividend_yield,
                                           option_type=side) for a in TWO)
        assert total == pytest.approx(vanillas, abs=1e-6)


@pytest.mark.parametrize("monitoring", ["maturity", "continuous"])
@pytest.mark.parametrize("make", [reverse_convertible, athena, phoenix])
def test_identical_assets_reduce_to_one_asset(make, monitoring):
    # Correlation 1 and equal parameters: the basket is the single stock.
    note, asset = make(2, 0.08, barrier=0.7, monitoring=monitoring), SKEWED[0]
    mc = basket_note("worst-of", note, [asset, asset], 1.0, RATE, 0.01)
    exact = note_pde(note, RATE, asset.volatility, asset.dividend_yield, 0.01, surface=asset.surface)
    # Two independent bridges on the same path count slightly too many touches.
    assert abs(mc["price"] - exact) < 4 * mc["standard_error"] + (2e-3 if monitoring == "continuous" else 3e-4)


def test_worst_of_reverse_convertible_is_bond_minus_worst_of_put():
    note = reverse_convertible(1, 0.10)
    mc = basket_note("worst-of", note, THREE, CORRELATION, RATE, 0.01)
    put = basket_option_bs("worst-of", "put", 1.0, 1.0, THREE, CORRELATION, RATE)
    discount = np.exp(-(RATE + 0.01) * np.array(note.times))
    expected = discount[-1] + note.coupon * discount.sum() - np.exp(-0.01) * put
    assert abs(mc["price"] - expected) < 4 * mc["standard_error"]


def test_worst_of_is_riskier_than_each_stock():
    note = athena(2, 0.10)
    worst = basket_note("worst-of", note, SKEWED, CORRELATION, RATE)
    best = basket_note("best-of", note, SKEWED, CORRELATION, RATE)
    singles = [note_mc(note, RATE, a.volatility, a.dividend_yield, surface=a.surface)["price"] for a in SKEWED]
    assert worst["price"] < min(singles) and best["price"] > max(singles)
    assert worst["worst_probability"].sum() == pytest.approx(1.0)
    assert worst["worst_probability"].argmax() == 2  # the most volatile stock


def test_fair_coupon():
    args = (SKEWED, CORRELATION, RATE, 0.01)
    coupon = basket_fair_coupon("worst-of", athena(2, 0.0), *args, target=0.98)
    assert basket_note("worst-of", athena(2, coupon), *args)["price"] == pytest.approx(0.98, abs=1e-9)


def test_sensitivities_match_the_closed_form():
    contract = ("worst-of", "put", 1.0, 1.0)
    mc = basket_sensitivities(lambda a, c: basket_option(*contract, a, c, RATE)["price"], THREE, CORRELATION)
    exact = basket_sensitivities(lambda a, c: basket_option_bs(*contract, a, c, RATE), THREE, CORRELATION)
    for key in ("delta", "vega", "correlation"):
        assert mc[key] == pytest.approx(exact[key], abs=0.01)
    assert exact["correlation"] < 0  # more correlation: the worst stock is less bad


def test_sensitivity_at_full_correlation_is_one_sided():
    price = partial(basket_option_bs, "worst-of", "put", 1.0, 1.0, risk_free_rate=RATE)
    result = basket_sensitivities(lambda a, c: price(assets=a, correlation=c), TWO, 1.0)
    assert np.isfinite(result["correlation"])


@pytest.mark.parametrize("bad", [1.2, [[1.0, 0.5], [0.4, 1.0]], [[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]]])
def test_invalid_correlations(bad):
    with pytest.raises(ValueError):
        correlation_matrix(bad, 3 if np.ndim(bad) and len(bad) == 3 else 2)


def test_best_of_continuous_barrier_is_refused():
    with pytest.raises(ValueError, match="best-of"):
        basket_note("best-of", athena(1, 0.1, monitoring="continuous"), TWO, 0.5, RATE)


HESTON = Heston(0.09, 2.0, 0.10, 0.8, -0.7)
MERTON = Merton(0.20, 0.8, -0.10, 0.15)
MODELS = {"heston": HESTON, "merton": MERTON, "bates": Bates(0.06, 2.0, 0.07, 0.6, -0.7, 0.5, -0.10, 0.15)}


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("strike,side", [(0.7, "put"), (1.0, "put"), (1.25, "call")])
def test_simulated_models_match_their_fourier_price(name, strike, side):
    asset = Asset(0.3, 0.01, model=MODELS[name])
    mc = basket_option("worst-of", side, strike, 1.0, [asset], 1.0, RATE, steps_per_year=100)
    exact = MODELS[name].price(np.exp(RATE - 0.01), strike, 1.0, np.exp(-RATE), side)
    assert abs(mc["price"] - exact) < 4 * mc["standard_error"]


def test_lsv_reprices_the_surface_after_calibration():
    t = np.array([0.25, 0.5, 1.0, 2.0])
    surface = SSVISurface(1.0, t, 0.3**2 * t, np.exp(0.03 * t), -0.6, 1.0, 0.4)
    asset = Asset(0.3, RATE - 0.03, model=calibrate_lsv(surface, HESTON, 1.0))
    for strike, side in ((0.8, "put"), (1.0, "put"), (1.2, "call")):
        mc = basket_option("worst-of", side, strike, 1.0, [asset], 1.0, RATE, steps_per_year=100)
        exact = black_scholes_price(spot=1.0, strike=strike, maturity=1.0, risk_free_rate=RATE, dividend_yield=RATE - 0.03,
                                    volatility=float(surface.implied_vol(strike, 1.0)), option_type=side)
        assert abs(mc["price"] - exact) < 4 * mc["standard_error"] + 1e-3


def test_joint_jumps_make_the_stocks_more_alike():
    assets = [Asset(0.3, 0.0, model=MERTON)] * 2
    price = lambda common: basket_option("worst-of", "put", 0.8, 1.0, assets, 0.5, RATE, common_jumps=common)
    apart, together = price(False), price(True)
    assert together["price"] < apart["price"] - 3 * apart["standard_error"]


def test_model_with_barrier_and_vega():
    assets = [Asset(0.3, 0.0, model=m) for m in (HESTON, MODELS["bates"])]
    watched, final = (basket_note("worst-of", athena(1, 0.1, barrier=0.6, monitoring=m), assets, 0.5, RATE)["price"]
                      for m in ("continuous", "maturity"))
    assert watched < final
    g = basket_sensitivities(lambda a, c: basket_note("worst-of", athena(1, 0.1), a, c, RATE, n_paths=20_000)["price"],
                             assets, 0.5)
    assert (g["vega"] < 0).all() and (g["delta"] > 0).all()


def test_surface_and_model_together_are_refused():
    with pytest.raises(ValueError, match="not both"):
        Asset(0.3, surface=SKEWED[0].surface, model=HESTON)
