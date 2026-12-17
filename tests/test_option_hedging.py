import numpy as np
import pandas as pd
import pytest

from quant_research.portfolio.note_hedging import hedge_note
from quant_research.portfolio.option_hedging import (
    COMPONENTS, STRATEGIES, book_greeks, hedge_book, realized_volatility, rolling_hedge, simulate_spots,
)
from quant_research.pricing.autocallable_models import athena, note_pde, phoenix, reverse_convertible
from quant_research.pricing.vanilla.black_scholes import black_scholes_price
from quant_research.pricing.vanilla.greeks import black_scholes_greeks, black_scholes_second_order_greeks

RATE, DIVIDEND, VOL = 0.04, 0.01, 0.20
CALL = ((1, "call", 100.0),)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_book_greeks_match_the_scalar_functions(kind):
    g = book_greeks(((2, kind, 105.0),), np.array([90.0, 110.0]), 0.5, VOL, RATE, DIVIDEND)
    for i, spot in enumerate((90.0, 110.0)):
        p = dict(spot=spot, strike=105.0, maturity=0.5, risk_free_rate=RATE, volatility=VOL,
                 dividend_yield=DIVIDEND, option_type=kind)
        expected = {"value": black_scholes_price(**p), **black_scholes_greeks(**p), **black_scholes_second_order_greeks(**p)}
        for name, value in g.items():
            assert value[i] == pytest.approx(2 * expected[name], rel=1e-10), name


def test_components_add_up_to_the_wealth():
    # Independent accounting: cash, shares and option, with moving volatility and costs.
    times, spots = simulate_spots(100, 0.25, 0.5, 60, 5, seed=2)
    implied = 0.2 + 0.05 * np.random.default_rng(1).random(spots.shape)
    r = hedge_book(CALL, 0.5, times, spots, implied, RATE, DIVIDEND, cost_bps=5, every=3)
    cash, shares = -r.values[0], np.zeros(5)
    for k in range(60):
        trade = r.shares[k] - shares
        cash = cash - trade * spots[k] - 5e-4 * np.abs(trade) * spots[k]
        shares = r.shares[k]
        dt = times[k + 1] - times[k]
        cash = cash * np.exp(RATE * dt) + shares * spots[k] * np.expm1(DIVIDEND * dt)
    wealth = cash + shares * spots[-1] - 5e-4 * np.abs(shares) * spots[-1] + np.maximum(spots[-1] - 100, 0)
    assert r.final == pytest.approx(wealth, abs=1e-10)
    frame = r.frame(2)
    assert frame[list(COMPONENTS)].sum(axis=1).to_numpy() == pytest.approx(frame["total"].to_numpy())


def test_hedging_error_is_centred_and_shrinks_like_the_square_root():
    spread = {}
    for steps in (20, 80, 320):
        times, spots = simulate_spots(100, VOL, 0.25, steps, 4000, drift=0.10, seed=3)
        final = hedge_book(CALL, 0.25, times, spots, VOL, RATE, DIVIDEND).final
        assert abs(final.mean()) < 4 * final.std() / np.sqrt(4000) + 0.01  # whatever the drift
        spread[steps] = final.std()
    assert spread[20] / spread[80] == pytest.approx(2, rel=0.12)
    assert spread[80] / spread[320] == pytest.approx(2, rel=0.12)
    # Derman & Kamal: sqrt(pi / 4) * vega * sigma / sqrt(N), at the money.
    vega = black_scholes_greeks(100, 100, 0.25, RATE, VOL, DIVIDEND)["vega"]
    assert spread[80] == pytest.approx(np.sqrt(np.pi / 4) * vega * VOL / np.sqrt(80), rel=0.1)


def test_buying_cheap_volatility():
    # Implied 20%, realized 30%. Hedging at the realized volatility locks the difference of the two prices.
    times, spots = simulate_spots(100, 0.30, 0.5, 1000, 2000, seed=4)
    locked = (black_scholes_price(100, 100, 0.5, RATE, 0.30, DIVIDEND)
              - black_scholes_price(100, 100, 0.5, RATE, 0.20, DIVIDEND)) * np.exp(RATE * 0.5)
    at_realized = hedge_book(CALL, 0.5, times, spots, 0.20, RATE, DIVIDEND, hedge_volatility=0.30).final
    at_implied = hedge_book(CALL, 0.5, times, spots, 0.20, RATE, DIVIDEND).final
    assert at_realized.mean() == pytest.approx(locked, abs=0.05)
    assert at_realized.std() < 0.3 * at_implied.std()
    assert at_implied.mean() > 0.8 * locked


def test_costs_band_and_unhedged():
    times, spots = simulate_spots(100, VOL, 0.25, 63, 500, seed=5)
    args = (CALL, 0.25, times, spots, VOL, RATE)
    daily, band = (hedge_book(*args, cost_bps=10, band=b) for b in (0.0, 0.05))
    assert daily.explained()["costs"].mean() < band.explained()["costs"].mean() < 0
    naked = hedge_book(*args, hedged=False)
    expected = np.maximum(spots[-1] - 100, 0) - naked.values[0] * np.exp(RATE * 0.25)
    assert naked.final == pytest.approx(expected)


def test_rolling_short_straddles():
    dates = pd.bdate_range("2020-01-01", periods=400)
    _, spots = simulate_spots(50.0, 0.15, 399 / 252, 399, seed=6)
    closes = pd.Series(spots[:, 0], dates)
    trades = rolling_hedge(closes, pd.Series(0.25, dates), cost_bps=0)
    assert len(trades) == 19 and (trades["start"].iloc[1:].to_numpy() == trades["end"].iloc[:-1].to_numpy()).all()
    assert trades["total"].mean() > 0  # sold at 25%, realized 15%
    assert trades[list(COMPONENTS)].sum(axis=1).to_numpy() == pytest.approx(trades["total"].to_numpy())


@pytest.mark.parametrize("change", [dict(every=0), dict(band=-1), dict(cost_bps=-1), dict(maturity=0.1)])
def test_invalid_hedges(change):
    times, spots = simulate_spots(100, VOL, 0.25, 10)
    with pytest.raises(ValueError):
        hedge_book(**{**dict(legs=CALL, maturity=0.25, times=times, spots=spots, implied_volatility=VOL, rate=RATE), **change})


NOTES = {
    "athena": athena(1, 0.10, barrier=0.8, frequency=2, first_call=0.5),
    "phoenix": phoenix(1, 0.10, barrier=0.8, coupon_barrier=0.85, frequency=4, first_call=0.5),
    "reverse": reverse_convertible(1, 0.08, barrier=0.8, monitoring="continuous", frequency=2),
}


@pytest.mark.parametrize("name", NOTES)
def test_note_hedge_replicates_on_average_and_improves(name):
    spread = []
    for steps in (64, 512):
        times, spots = simulate_spots(1.0, 0.25, 1.0, steps, 800, drift=0.08, seed=7)
        r = hedge_note(NOTES[name], times, spots, 0.03, 0.25, 0.01, space_steps=400)
        assert r.values[0, 0] == pytest.approx(note_pde(NOTES[name], 0.03, 0.25, 0.01), abs=1e-3)
        assert r.wealth[0] == pytest.approx(0.0, abs=1e-12)
        spread.append(r.final.std())
        # A barrier watched at discrete dates is touched less often than in the model: the seller gains.
        tolerance = 4 * r.final.std() / np.sqrt(800) + (0.02 if name == "reverse" else 1e-3)
        assert abs(r.final.mean()) < tolerance
    assert spread[1] < 0.7 * spread[0]
    unhedged = hedge_note(NOTES[name], times, spots, 0.03, 0.25, 0.01, max_shares=0.0, space_steps=400).final.std()
    assert spread[1] < 0.5 * unhedged


def test_barrier_shift_is_paid_by_the_client_and_protects_the_bank():
    note = NOTES["athena"]
    safer = athena(1, 0.10, barrier=0.77, frequency=2, first_call=0.5)
    times, spots = simulate_spots(1.0, 0.25, 1.0, 64, 400, seed=8)
    plain, shifted = (hedge_note(note, times, spots, 0.03, 0.25, hedge_with=h, space_steps=400) for h in (None, safer))
    assert shifted.values[0, 0] > plain.values[0, 0]
    assert shifted.final.mean() > plain.final.mean()
    assert np.quantile(shifted.final, 0.05) > np.quantile(plain.final, 0.05)


def test_note_hedge_checks_the_dates():
    times, spots = simulate_spots(1.0, 0.25, 1.0, 5, 10)
    with pytest.raises(ValueError, match="observation date"):
        hedge_note(NOTES["athena"], times, spots, 0.03, 0.25)


def test_realized_volatility():
    _, spots = simulate_spots(100, 0.3, 4.0, 4000, seed=9)
    assert realized_volatility(spots, 0.001)[0] == pytest.approx(0.3, rel=0.05)
