"""Delta hedging of a sold autocallable or reverse convertible.

The bank sells the note at its model value and holds the delta in shares. Between
two dates the note follows the pricing PDE; on observation dates it pays coupons
or is called. One PDE solution per date gives the value and the delta at every
spot, hence for all the paths at once.

Levels are fractions of the initial fixing and amounts fractions of the notional.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from quant_research.pricing.autocallable_models import Note, _solve_grid


@dataclass(frozen=True, eq=False)
class NoteHedge:
    """Arrays have one row per date and one column per path."""

    times: np.ndarray
    spots: np.ndarray
    shares: np.ndarray        # held after each date
    values: np.ndarray        # note value after the events of the date
    wealth: np.ndarray        # bank: hedge + cash - note
    end: np.ndarray           # date index at which the note stopped
    called: np.ndarray

    @property
    def final(self):
        return self.wealth[-1]


def _profiles(note, t, rate, volatility, dividend_yield, space_steps, steps_per_year, missed):
    """Value and delta on a grid at date ``t``, for every number of missed coupons."""
    left = [i for i, date in enumerate(note.times) if date > t + 1e-9]
    rest = replace(note, times=tuple(note.times[i] - t for i in left),
                   autocall_triggers=tuple(note.autocall_triggers[i] for i in left),
                   coupon_barriers=tuple(note.coupon_barriers[i] for i in left))
    x, intact, breached = _solve_grid(rest, rate, volatility, dividend_yield, 0.0, None, missed, volatility,
                                      space_steps, steps_per_year)
    slope = lambda v: np.gradient(v, x, axis=0) / np.exp(x)[:, None]
    return x, (intact, slope(intact)), (breached, slope(breached))


def hedge_note(note: Note, times, spots, rate, volatility, dividend_yield=0.0, hedge_with: Note | None = None,
               max_shares=None, cost_bps=0.0, space_steps=500, steps_per_year=60) -> NoteHedge:
    """Sell ``note`` at model value and hedge it on each date of ``times``.

    ``volatility`` prices and hedges; the paths may realize another one.
    ``hedge_with`` is an optional, more generous note whose price is charged and
    whose delta is used instead. With a slightly lower protection barrier, the
    bank hedges a payoff that is never below the real one: a "barrier shift". ``max_shares`` caps the hedge. No issuer spread: the bank is
    supposed to fund itself at ``rate``.
    """
    times, spots = np.asarray(times, dtype=float), np.asarray(spots, dtype=float)
    if spots.ndim != 2 or spots.shape[0] != len(times):
        raise ValueError("spots needs one row per date and one column per path.")
    dates = [int(np.abs(times - t).argmin()) for t in note.times]
    if not np.allclose(times[dates], note.times, atol=1e-6) or abs(times[-1] - note.maturity) > 1e-6:
        raise ValueError("every observation date must belong to times, which must end at maturity.")
    model = hedge_with or note
    if model.times != note.times or model.memory != note.memory or model.monitoring != note.monitoring:
        raise ValueError("hedge_with may only change levels and coupons.")
    event = {k: i for i, k in enumerate(dates)}
    continuous = note.monitoring == "continuous"

    n = spots.shape[1]
    cost_rate = cost_bps / 1e4
    alive, called = np.ones(n, dtype=bool), np.zeros(n, dtype=bool)
    missed, hit = np.zeros(n, dtype=int), np.zeros(n, dtype=bool)
    end = np.full(n, len(times) - 1)
    shares, cash = np.zeros(n), np.zeros(n)
    history = {name: np.zeros(spots.shape) for name in ("shares", "values", "wealth")}

    for k, t in enumerate(times):
        s = spots[k]
        if k:
            dt = t - times[k - 1]
            cash = cash * np.exp(rate * dt) + shares * spots[k - 1] * np.expm1(dividend_yield * dt)
        if continuous:
            hit |= alive & (s <= note.protection_barrier)
        if k in event:
            i = event[k]
            pays = alive & (s >= note.coupon_barriers[i])
            cash = cash - np.where(pays, note.coupon * (1 + (missed if note.memory else 0)), 0.0)
            missed = np.where(pays, 0, missed + 1)
            now = alive & (s >= note.autocall_triggers[i])
            cash = cash - now
            called |= now
            end[now] = k
            alive = alive & ~now
            if k == len(times) - 1:
                lost = hit if continuous else s < note.protection_barrier
                cash = cash - np.where(alive, np.where(lost, np.minimum(s / note.strike, 1.0), 1.0), 0.0)
                alive = np.zeros(n, dtype=bool)

        value, target = np.zeros(n), np.zeros(n)
        if alive.any():
            most = int(missed[alive].max()) if note.memory else 0
            x, intact, breached = _profiles(model, t, rate, volatility, dividend_yield, space_steps, steps_per_year, most)
            for column in (np.unique(missed[alive]) if note.memory else [0]):
                for touched, (v, d) in ((False, intact), (True, breached)):
                    who = alive & (hit == touched) & ((missed == column) | (not note.memory))
                    if who.any():
                        value[who] = np.interp(np.log(s[who]), x, v[:, column])
                        target[who] = np.interp(np.log(s[who]), x, d[:, column])
        if max_shares is not None:
            target = np.clip(target, -max_shares, max_shares)
        if k == 0:
            cash = cash + value  # price received from the client
        cash = cash - (target - shares) * s - cost_rate * np.abs(target - shares) * s
        shares = target
        history["shares"][k], history["values"][k] = shares, value
        history["wealth"][k] = cash + shares * s - value
    return NoteHedge(times, spots, history["shares"], history["values"], history["wealth"], end, called)
