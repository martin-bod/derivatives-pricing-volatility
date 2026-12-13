import math

import numpy as np
import pandas as pd
import pytest
import QuantLib as ql

from quant_research.models.volatility.fourier import (
    Bates, BlackScholes, Heston, Merton, calibrate, fit_errors,
)
from quant_research.models.volatility.garch import (
    conditional_variance, ewma_volatility, fit_garch, qlike,
)
from quant_research.models.volatility.historical import fit_merton, normal_log_likelihood
from quant_research.models.volatility.implied import (
    black_price, black_vega, build_smiles, early_exercise_premium, implied_forward,
    implied_volatility,
)
from quant_research.models.volatility.local_vol import SSVISurface, calibrate_ssvi
from quant_research.models.volatility.lsv import simulate_lsv
from quant_research.models.volatility.sabr import calibrate_sabr, sabr_implied_vol
from quant_research.pricing.vanilla.binomial import binomial_option_price

HESTON = Heston(0.05, 2.0, 0.06, 0.8, -0.7)
BATES = Bates(0.04, 2.0, 0.05, 0.6, -0.7, 0.5, -0.1, 0.1)
SURFACE = SSVISurface(100.0, np.array([0.1, 0.5, 1.0, 2.0]), np.array([0.004, 0.02, 0.041, 0.085]),
                      100.0 * np.exp(0.03 * np.array([0.1, 0.5, 1.0, 2.0])), -0.6, 1.0, 0.45)


def quantlib_price(model, strike, days, option_type):
    today = ql.Date(15, 1, 2025)
    ql.Settings.instance().evaluationDate = today
    count = ql.Actual365Fixed()
    rate = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.04, count))
    dividend = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.01, count))
    spot = ql.QuoteHandle(ql.SimpleQuote(100.0))
    args = (rate, dividend, spot, model.v0, model.kappa, model.theta, model.xi, model.rho)
    if isinstance(model, Bates):
        process = ql.BatesProcess(*args, model.jump_intensity, model.jump_mean, model.jump_volatility)
        engine = ql.BatesEngine(ql.BatesModel(process), 192)
    else:
        engine = ql.AnalyticHestonEngine(ql.HestonModel(ql.HestonProcess(*args)), 192)
    side = ql.Option.Call if option_type == "call" else ql.Option.Put
    option = ql.VanillaOption(ql.PlainVanillaPayoff(side, strike), ql.EuropeanExercise(today + days))
    option.setPricingEngine(engine)
    return option.NPV()


def synthetic_quotes(model):
    frames = []
    for t in (0.1, 0.5, 1.0, 2.0):
        k = np.linspace(-1.8, 1.2, 13) * 0.22 * np.sqrt(t)
        side = np.where(k >= 0, "call", "put")
        mid = model.price(100.0, 100.0 * np.exp(k), t, 1.0, side)
        iv = implied_volatility(mid, 100.0, 100.0 * np.exp(k), t, 1.0, side)
        frames.append(pd.DataFrame(dict(maturity=t, strike=100.0 * np.exp(k), k=k, option_type=side, forward=100.0,
                                        discount=1.0, mid=mid, iv=iv, vega=black_vega(100.0, 100.0 * np.exp(k), t, iv))))
    return pd.concat(frames, ignore_index=True)


def test_implied_volatility_round_trip():
    strikes = np.array([60.0, 90.0, 100.0, 120.0])
    for side in ("call", "put"):
        for vol in (0.08, 0.2, 0.9):
            price = black_price(100.0, strikes, 0.5, vol, 0.98, side)
            keep = price - 0.98 * np.maximum((100 - strikes) * (1 if side == "call" else -1), 0) > 1e-8
            result = implied_volatility(price, 100.0, strikes, 0.5, 0.98, side)
            np.testing.assert_allclose(result[keep], vol, atol=1e-6)


def test_implied_volatility_rejects_arbitrage_prices():
    assert np.isnan(implied_volatility(9.0, 110.0, 100.0, 1.0))
    assert np.isnan(implied_volatility(111.0, 110.0, 100.0, 1.0))


@pytest.mark.parametrize("model", [HESTON, BATES, Heston(0.03, 6.0, 0.05, 2.0, -0.6)])
@pytest.mark.parametrize("days", [14, 182, 730])
def test_fourier_prices_match_quantlib(model, days):
    t = days / 365
    forward, discount = 100.0 * math.exp(0.03 * t), math.exp(-0.04 * t)
    for strike in (80.0, 95.0, 100.0, 110.0):
        for side in ("call", "put"):
            assert model.price(forward, strike, t, discount, side) == pytest.approx(
                quantlib_price(model, strike, days, side), abs=1e-4)


def test_merton_matches_the_poisson_series():
    model, t = Merton(0.15, 0.8, -0.1, 0.15), 0.75
    strikes = np.array([70.0, 90.0, 100.0, 115.0])
    mean_jump = math.exp(-0.1 + 0.5 * 0.15**2)
    series = 0.0
    for n in range(40):
        weight = math.exp(-0.8 * t) * (0.8 * t) ** n / math.factorial(n)
        forward = 100.0 * math.exp(-0.8 * (mean_jump - 1.0) * t) * mean_jump**n
        series = series + weight * black_price(forward, strikes, t, math.sqrt(0.15**2 + n * 0.15**2 / t))
    np.testing.assert_allclose(model.price(100.0, strikes, t), series, atol=1e-7)


def test_black_scholes_has_a_flat_smile():
    np.testing.assert_allclose(BlackScholes(0.25).implied_vol(np.linspace(-0.4, 0.3, 8), 0.5), 0.25, atol=1e-8)


@pytest.mark.parametrize("model", [HESTON, Merton(0.12, 0.5, -0.15, 0.12)])
def test_calibration_recovers_known_parameters(model):
    quotes = synthetic_quotes(model)
    fitted = calibrate(type(model), quotes)
    assert fit_errors(fitted, quotes)["error"].abs().max() < 1e-4
    np.testing.assert_allclose(fitted.parameters(), model.parameters(), rtol=0.02)


def test_bates_calibration_reprices():
    quotes = synthetic_quotes(BATES)
    assert fit_errors(calibrate(Bates, quotes), quotes)["error"].abs().max() < 1e-3


@pytest.mark.parametrize("beta", [0.5, 1.0])
def test_sabr_matches_quantlib_and_recalibrates(beta):
    alpha = 0.2 * 100.0 ** (1 - beta)
    strikes = np.array([70.0, 85.0, 99.9, 100.0, 115.0, 140.0])
    vols = sabr_implied_vol(100.0, strikes, 0.5, alpha, beta, -0.5, 0.9)
    expected = [ql.sabrVolatility(k, 100.0, 0.5, alpha, beta, 0.9, -0.5) for k in strikes]
    np.testing.assert_allclose(vols, expected, atol=1e-8)
    fit = calibrate_sabr(100.0, strikes, 0.5, vols, beta)
    np.testing.assert_allclose([fit.alpha, fit.rho, fit.nu], [alpha, -0.5, 0.9], rtol=1e-4)


def test_ssvi_calibration_recovers_the_surface():
    frames = [pd.DataFrame(dict(maturity=t, k=k, iv=SURFACE.implied_vol_k(k, t), forward=SURFACE.forward(t)))
              for t in SURFACE.maturities for k in [np.linspace(-0.5, 0.3, 15) * np.sqrt(t)]]
    fitted = calibrate_ssvi(pd.concat(frames), 100.0)
    for t in SURFACE.maturities:
        k = np.linspace(-0.4, 0.3, 9) * np.sqrt(t)
        np.testing.assert_allclose(fitted.implied_vol_k(k, t), SURFACE.implied_vol_k(k, t), atol=2e-4)


def test_ssvi_has_no_static_arbitrage():
    k = np.linspace(-1.0, 1.0, 401)
    for t in (0.05, 0.3, 1.0, 3.0):
        assert SURFACE.density_factor(k, t).min() > 0
        assert np.all((t + 0.05) * SURFACE.implied_vol_k(k, t + 0.05) ** 2 > t * SURFACE.implied_vol_k(k, t) ** 2)


def test_dupire_matches_finite_differences_of_call_prices():
    # Independent check: Dupire's formula on undiscounted call prices in K, T.
    def call(k, t):
        return black_price(1.0, np.exp(k), t, SURFACE.implied_vol_k(k, t))

    t, ht, hk = 0.8, 1e-3, 1e-2
    for k in (-0.3, -0.1, 0.0, 0.15):
        x = np.exp(k)
        c_t = (call(k, t + ht) - call(k, t - ht)) / (2 * ht)
        prices = [call(np.log(x + d), t) for d in (hk, 0, -hk)]
        c_xx = (prices[0] - 2 * prices[1] + prices[2]) / hk**2
        assert SURFACE.local_vol_k(k, t) == pytest.approx(np.sqrt(2 * c_t / (x**2 * c_xx)), rel=2e-3)


@pytest.mark.parametrize("mixing", [0.0, 1.0])
def test_lsv_reprices_the_implied_surface(mixing):
    paths = simulate_lsv(SURFACE, HESTON, 1.0, mixing=mixing, n_steps=100, n_paths=60_000)
    k = np.array([-0.3, -0.15, 0.0, 0.1])
    np.testing.assert_allclose(paths.implied_vol(k, 1.0), SURFACE.implied_vol_k(k, 1.0), atol=5e-3)


def simulate_garch(n, omega, alpha, gamma, beta, seed):
    z = np.random.default_rng(seed).standard_normal(n)
    e, variance = np.empty(n), omega / (1 - alpha - 0.5 * gamma - beta)
    for i in range(n):
        e[i] = np.sqrt(variance) * z[i]
        variance = omega + (alpha + gamma * (e[i] < 0)) * e[i] ** 2 + beta * variance
    return e


def test_garch_recursion_matches_a_plain_loop():
    e = np.random.default_rng(0).standard_normal(50)
    variance = [1.3]
    for x in e:
        variance.append(0.05 + (0.04 + 0.1 * (x < 0)) * x**2 + 0.85 * variance[-1])
    np.testing.assert_allclose(conditional_variance(e, 0.05, 0.04, 0.1, 0.85, 1.3), variance)


def test_garch_recovers_simulated_parameters():
    e = simulate_garch(30_000, 0.03, 0.04, 0.12, 0.87, seed=1)
    fit = fit_garch(e / 100, distribution="normal")
    np.testing.assert_allclose([fit.alpha, fit.gamma, fit.beta], [0.04, 0.12, 0.87], atol=0.02)
    assert fit.persistence == pytest.approx(0.97, abs=0.01)


def test_garch_forecast_converges_to_the_long_run_level():
    fit = fit_garch(simulate_garch(5_000, 0.05, 0.08, 0.0, 0.87, seed=2) / 100, asymmetric=False, distribution="normal")
    assert fit.forecast(20_000)[-1] == pytest.approx(fit.long_run_volatility, rel=1e-2)
    assert fit.gamma == 0.0


def test_qlike_prefers_the_true_volatility():
    r = np.random.default_rng(3).standard_normal(20_000) * 0.01
    true = np.full(r.size, 0.01 * np.sqrt(252))
    assert qlike(r, true) < min(qlike(r, 0.7 * true), qlike(r, 1.4 * true))
    assert ewma_volatility(r).shape == r.shape


def test_build_smiles_recovers_the_volatility_and_filters_bad_quotes():
    strikes = np.arange(80.0, 121.0, 2.0)
    forward, discount = 101.0, np.exp(-0.04 * 0.5)
    frames = []
    for side in ("call", "put"):
        mid = black_price(forward, strikes, 0.5, 0.2, discount, side)
        frames.append(pd.DataFrame(dict(ticker="^TEST", expiry="2027-01-01", maturity=0.5, spot=100.0, rate=0.04, option_type=side,
                                        strike=strikes, bid=mid * 0.995, ask=mid * 1.005)))
    chain = pd.concat(frames, ignore_index=True)
    chain.loc[(chain["strike"] == 90.0), "bid"] = 0.0
    chain.loc[(chain["strike"] == 110.0), ["bid", "ask"]] *= 1.4  # stale quote
    smiles = build_smiles(chain)
    assert smiles["forward"].iloc[0] == pytest.approx(forward, abs=1e-6)
    np.testing.assert_allclose(smiles["iv"], 0.2, atol=1e-4)
    assert not {90.0, 110.0} & set(smiles["strike"])
    assert (smiles["option_type"] == np.where(smiles["strike"] < forward, "put", "call")).all()


def test_build_smiles_explains_empty_quotes():
    chain = pd.DataFrame(dict(ticker="^TEST", expiry="x", maturity=0.5, spot=100.0, rate=0.04, option_type=["call", "put"] * 5,
                              strike=np.repeat(np.arange(98.0, 103.0), 2), bid=0.0, ask=0.0))
    with pytest.raises(ValueError, match="market hours"):
        build_smiles(chain)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_early_exercise_premium_matches_the_vanilla_tree(option_type):
    strikes = np.array([85.0, 100.0, 115.0])
    premium = early_exercise_premium(100.0, strikes, 1.0, 0.04, 0.02, 0.2, option_type, steps=500)
    for strike, value in zip(strikes, premium):
        args = dict(spot=100.0, strike=strike, maturity=1.0, risk_free_rate=0.04, volatility=0.2,
                    dividend_yield=0.02, option_type=option_type, steps=1000)
        expected = (binomial_option_price(**args, exercise_style="american")
                    - binomial_option_price(**args, exercise_style="european"))
        assert value == pytest.approx(expected, abs=0.01)


def test_build_smiles_removes_the_american_bias():
    # American prices of a flat 20% volatility must give back a flat 20% smile.
    strikes = np.arange(80.0, 126.0, 3.0)
    frames = []
    for side in ("call", "put"):
        mid = np.array([binomial_option_price(spot=100.0, strike=k, maturity=1.5, risk_free_rate=0.04, volatility=0.2,
                                              dividend_yield=0.01, option_type=side, exercise_style="american", steps=600)
                        for k in strikes])
        frames.append(pd.DataFrame(dict(ticker="TEST", expiry="x", maturity=1.5, spot=100.0, rate=0.04, option_type=side,
                                        strike=strikes, bid=mid * 0.999, ask=mid * 1.001)))
    chain = pd.concat(frames, ignore_index=True)
    corrected, naive = build_smiles(chain), build_smiles(chain, american=False)
    assert corrected["forward"].iloc[0] == pytest.approx(100.0 * np.exp(0.03 * 1.5), abs=0.05)
    np.testing.assert_allclose(corrected["iv"], 0.2, atol=1e-3)
    assert (naive["iv"] - 0.2).abs().max() > 5e-3


def simulate_merton_returns(n, seed):
    rng = np.random.default_rng(seed)
    jumps = rng.poisson(8.0 / 252, n)
    return (0.1 / 252 + 0.25 / np.sqrt(252) * rng.standard_normal(n)
            + jumps * -0.02 + np.sqrt(jumps) * 0.06 * rng.standard_normal(n)), jumps


def test_historical_merton_recovers_simulated_parameters():
    returns, jumps = simulate_merton_returns(40_000, seed=5)
    fit = fit_merton(returns)
    assert fit.model.volatility == pytest.approx(0.25, rel=0.02)
    assert fit.model.jump_intensity == pytest.approx(8.0, rel=0.15)
    assert fit.model.jump_mean == pytest.approx(-0.02, abs=0.006)
    assert fit.model.jump_volatility == pytest.approx(0.06, rel=0.1)
    assert fit.total_volatility == pytest.approx(returns.std() * np.sqrt(252), rel=0.02)
    probability = fit.jump_probability(returns)
    assert probability[jumps > 0].mean() > 10 * probability[jumps == 0].mean()
    assert fit.log_likelihood > normal_log_likelihood(returns)


def test_historical_merton_density_integrates_to_one():
    fit = fit_merton(simulate_merton_returns(3_000, seed=6)[0])
    grid = np.linspace(-0.6, 0.6, 200_001)
    assert np.exp(fit.log_density(grid)).sum() * (grid[1] - grid[0]) == pytest.approx(1.0, abs=1e-4)


def test_implied_forward_with_widely_spaced_strikes():
    strikes = np.array([110.0, 120.0, 125.0, 130.0, 135.0, 145.0])
    sides = [pd.DataFrame(dict(strike=strikes, bid=p - 0.01, ask=p + 0.01)) for p in
             (black_price(128.5, strikes, 0.25, 0.5, np.exp(-0.01), side) for side in ("call", "put"))]
    assert implied_forward(*sides, spot=127.5, rate=0.04, maturity=0.25) == pytest.approx(128.5, abs=1e-6)
