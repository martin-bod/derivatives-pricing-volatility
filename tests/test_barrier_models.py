import itertools

import numpy as np
import pytest
import QuantLib as ql

from quant_research.pricing.barrier_models import (
    BARRIER_TYPES,
    LocalVolSurface,
    barrier_bs_price,
    barrier_greeks,
    barrier_mc_price,
    barrier_pde_price,
    discrete_monitoring_barrier,
)
from quant_research.pricing.structured_products import price_structured_product_mc
from quant_research.pricing.vanilla.black_scholes import black_scholes_price
from quant_research.pricing.vanilla.greeks import black_scholes_greeks

MARKET = dict(spot=100.0, strike=100.0, maturity=1.0, risk_free_rate=0.04,
              volatility=0.20, dividend_yield=0.01)
CONTRACTS = list(itertools.product(BARRIER_TYPES, ("call", "put")))


def default_barrier(barrier_type):
    return 80.0 if barrier_type.startswith("down") else 120.0


def quantlib_price(barrier_type, option_type, spot, strike, barrier):
    today = ql.Date(15, 1, 2025)
    ql.Settings.instance().evaluationDate = today
    count = ql.Actual365Fixed()
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(spot)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, 0.01, count)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, 0.04, count)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), 0.20, count)),
    )
    kind = {"down-and-in": ql.Barrier.DownIn, "down-and-out": ql.Barrier.DownOut,
            "up-and-in": ql.Barrier.UpIn, "up-and-out": ql.Barrier.UpOut}[barrier_type]
    option = ql.BarrierOption(
        kind, barrier, 0.0,
        ql.PlainVanillaPayoff(ql.Option.Call if option_type == "call" else ql.Option.Put, strike),
        ql.EuropeanExercise(today + 365))
    option.setPricingEngine(ql.AnalyticBarrierEngine(process))
    return option.NPV()


@pytest.mark.parametrize("barrier_type,option_type", CONTRACTS)
@pytest.mark.parametrize("strike", [70.0, 90.0, 100.0, 110.0, 130.0])
def test_closed_form_matches_quantlib(barrier_type, option_type, strike):
    barrier = default_barrier(barrier_type)
    for spot in (85.0, 100.0, 115.0):
        price = barrier_bs_price(**{**MARKET, "spot": spot, "strike": strike}, barrier=barrier,
                                 barrier_type=barrier_type, option_type=option_type)
        assert price == pytest.approx(
            quantlib_price(barrier_type, option_type, spot, strike, barrier), abs=1e-8)


@pytest.mark.parametrize("barrier_type,option_type", CONTRACTS)
def test_pde_and_mc_match_closed_form(barrier_type, option_type):
    contract = dict(MARKET, barrier=default_barrier(barrier_type),
                    barrier_type=barrier_type, option_type=option_type)
    exact = barrier_bs_price(**contract)
    assert barrier_pde_price(**contract) == pytest.approx(exact, abs=5e-3)
    mc = barrier_mc_price(**contract, n_paths=60_000, n_steps=20)
    assert abs(mc["price"] - exact) < 4.0 * mc["standard_error"]


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("side", ["down", "up"])
def test_in_out_parity_including_knocked_spots(side, option_type):
    spots = np.linspace(60.0, 140.0, 33)
    contract = dict(MARKET, spot=spots, barrier=80.0 if side == "down" else 120.0,
                    option_type=option_type)
    total = sum(barrier_bs_price(**contract, barrier_type=f"{side}-and-{kind}") for kind in ("in", "out"))
    vanilla = [black_scholes_price(**{**MARKET, "spot": s}, option_type=option_type) for s in spots]
    np.testing.assert_allclose(total, vanilla, atol=1e-10)


def test_knocked_at_inception():
    contract = dict(MARKET, spot=75.0, barrier=80.0, option_type="put")
    vanilla = black_scholes_price(**{**MARKET, "spot": 75.0}, option_type="put")
    for price in (barrier_bs_price, barrier_pde_price):
        assert price(**contract, barrier_type="down-and-out") == 0.0
        assert price(**contract, barrier_type="down-and-in") == pytest.approx(vanilla, abs=1e-8)
    assert barrier_mc_price(**contract, barrier_type="down-and-in")["touch_probability"] == 1.0


def test_legacy_monte_carlo_detects_the_barrier():
    price = price_structured_product_mc(
        "Barrier Option", **MARKET, barrier=80.0, barrier_type="down-and-in",
        option_type="put", n_paths=60_000, n_steps=50)
    exact = barrier_bs_price(**MARKET, barrier=80.0, barrier_type="down-and-in", option_type="put")
    assert price == pytest.approx(exact, abs=0.15)


def test_discrete_monitoring_correction():
    contract = dict(MARKET, barrier_type="down-and-out", option_type="put")
    shifted = discrete_monitoring_barrier(85.0, 0.20, 1 / 50, "down-and-out")
    assert shifted < 85.0
    mc = barrier_mc_price(**contract, barrier=85.0, n_paths=100_000, n_steps=50, monitoring="discrete")
    assert abs(mc["price"] - barrier_bs_price(**contract, barrier=shifted)) < 4 * mc["standard_error"]


def test_models_collapse_to_black_scholes():
    contract = dict(MARKET, barrier=80.0, n_paths=20_000, n_steps=25)
    reference = barrier_mc_price(**contract)["price"]
    flat = LocalVolSurface(100.0, 0.04, 0.01, 0.20, skew=0.0)
    assert barrier_mc_price(**contract, model="local-vol", local_vol_surface=flat)["price"] == pytest.approx(reference)
    exact = barrier_bs_price(**MARKET, barrier=80.0)
    for kwargs in (dict(model="heston", vol_of_vol=0.0), dict(model="merton", jump_intensity=0.0)):
        mc = barrier_mc_price(**contract, **kwargs)
        assert abs(mc["price"] - exact) < 4.0 * mc["standard_error"]


@pytest.mark.parametrize("model", ["merton", "heston"])
def test_discounted_spot_is_a_martingale(model):
    # An "in" call with a barrier already touched and a tiny strike pays S_T.
    mc = barrier_mc_price(**{**MARKET, "strike": 1e-6}, barrier=100.0, barrier_type="down-and-in",
                          option_type="call", model=model, n_paths=60_000, n_steps=50)
    assert abs(mc["price"] - 100.0 * np.exp(-0.01)) < 4.0 * mc["standard_error"]


@pytest.mark.parametrize("strike", [80.0, 100.0, 120.0])
def test_local_vol_reprices_the_implied_surface(strike):
    surface = LocalVolSurface(100.0, 0.04, 0.01, 0.20, skew=-0.15)
    # Knocked "in" = vanilla under local vol.
    price = barrier_pde_price(**{**MARKET, "strike": strike}, barrier=100.0, barrier_type="down-and-in",
                              option_type="call", local_vol_surface=surface)
    implied = float(surface.implied_vol(strike, 1.0))
    expected = black_scholes_price(**{**MARKET, "strike": strike, "volatility": implied}, option_type="call")
    assert price == pytest.approx(expected, abs=0.02)


def test_local_vol_pde_and_mc_agree():
    surface = LocalVolSurface(100.0, 0.04, 0.01, 0.20, skew=-0.15)
    contract = dict(MARKET, barrier=80.0, local_vol_surface=surface)
    mc = barrier_mc_price(**contract, model="local-vol", n_paths=60_000, n_steps=100)
    assert abs(mc["price"] - barrier_pde_price(**contract)) < 4.0 * mc["standard_error"]


def test_greeks_of_a_knocked_in_option_are_vanilla():
    greeks = barrier_greeks(**{**MARKET, "spot": 75.0}, barrier=80.0)
    vanilla = black_scholes_greeks(**{**MARKET, "spot": 75.0}, option_type="put")
    for name, value in vanilla.items():
        assert greeks[name] == pytest.approx(value, rel=1e-4, abs=1e-4)


@pytest.mark.parametrize("barrier_type,option_type", CONTRACTS)
def test_greeks_satisfy_the_black_scholes_pde(barrier_type, option_type):
    spots = np.array([83.0, 92.0, 100.0, 108.0, 117.0])
    g = barrier_greeks(**{**MARKET, "spot": spots}, barrier=default_barrier(barrier_type),
                       barrier_type=barrier_type, option_type=option_type)
    residual = (g["theta"] + 0.03 * spots * g["delta"]
                + 0.5 * 0.04 * spots**2 * g["gamma"] - 0.04 * g["price"])
    np.testing.assert_allclose(residual, 0.0, atol=2e-3)


def test_greeks_do_not_straddle_the_barrier():
    # Just above H, a central bump across H would give a delta of the wrong size
    # and a huge gamma; compare with a tiny bump fully on the live side.
    contract = dict(MARKET, barrier=80.0, barrier_type="down-and-out", option_type="put")
    f = lambda s: barrier_bs_price(**{**contract, "spot": s})
    spot, eps = 80.01, 1e-3
    expected = (f(spot + eps) - f(spot - eps)) / (2 * eps)
    greeks = barrier_greeks(**{**contract, "spot": spot})
    assert greeks["delta"] == pytest.approx(expected, rel=1e-3)
    assert abs(greeks["gamma"]) < 1.0


@pytest.mark.parametrize("barrier_type,option_type", [("down-and-in", "put"), ("up-and-out", "call")])
def test_pde_and_mc_greeks_match_analytic(barrier_type, option_type):
    contract = dict(MARKET, barrier=default_barrier(barrier_type),
                    barrier_type=barrier_type, option_type=option_type)
    exact = barrier_greeks(**contract)
    pde = barrier_greeks(**contract, method="pde")
    mc = barrier_greeks(**contract, method="mc", n_paths=100_000, n_steps=25)
    for name, pde_tol, mc_tol in (("delta", 2e-3, 0.02), ("gamma", 1e-3, 0.01),
                                  ("vega", 0.1, 1.5), ("theta", 0.05, 0.3), ("rho", 0.1, 1.5)):
        assert pde[name] == pytest.approx(exact[name], abs=pde_tol), name
        assert mc[name] == pytest.approx(exact[name], abs=mc_tol), name


@pytest.mark.parametrize("bad", [dict(spot=-1.0), dict(barrier=0.0), dict(volatility=0.0),
                                 dict(barrier_type="sideways"), dict(option_type="straddle")])
def test_invalid_inputs(bad):
    with pytest.raises(ValueError):
        barrier_bs_price(**{**MARKET, "barrier": 80.0, **bad})
