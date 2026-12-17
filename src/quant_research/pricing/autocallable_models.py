"""Reverse convertibles and autocallable notes on a single underlying.

One term sheet, ``Note``, covers the whole family. On each observation date:

1. coupon: paid if the underlying is at or above the coupon barrier. With
   ``memory`` the coupons missed so far are paid as well;
2. early redemption: at or above the autocall trigger the note repays 100% and
   stops.

At maturity, if it was never called, the note repays 100%, or S_T / strike when
the protection barrier has been breached and S_T finishes below the strike.

Two independent engines share these rules and cross-check each other:

* ``note_pde``  - finite differences, constant or local volatility; prices and
  Greeks for every spot at once;
* ``note_mc``   - Monte Carlo; also returns call probabilities and losses.

Conventions
-----------
* Levels are fractions of the initial fixing (spot 1.0 = initial level) and
  prices are fractions of the notional.
* Every flow is owed by the issuer: it is discounted at ``risk_free_rate +
  issuer_spread`` while the underlying drifts at ``risk_free_rate - q``.
* Greeks are per unit: vega per 1.00 of volatility, rho per 1.00 of rate, theta
  per year, credit per 1.00 of issuer spread.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import solve_banded

from quant_research.pricing.barrier_models import barrier_bs_price
from quant_research.pricing.digital_models import digital_price
from quant_research.pricing.vanilla.black_scholes import black_scholes_price

MONITORING = ("maturity", "continuous")
NEVER = np.inf


@dataclass(frozen=True)
class Note:
    """Term sheet. ``autocall_triggers`` and ``coupon_barriers`` hold one level
    per observation date; ``NEVER`` disables the event on that date."""

    times: tuple
    coupon: float                     # per observation period, fraction of notional
    autocall_triggers: tuple
    coupon_barriers: tuple
    protection_barrier: float
    monitoring: str = "maturity"
    memory: bool = False
    strike: float = 1.0

    def __post_init__(self):
        for name in ("times", "autocall_triggers", "coupon_barriers"):
            object.__setattr__(self, name, tuple(float(x) for x in getattr(self, name)))
        times = np.array(self.times)
        if times.size == 0 or not np.all(np.isfinite(times)) or times[0] <= 0 or np.any(np.diff(times) <= 0):
            raise ValueError("observation times must be positive and strictly increasing.")
        if not len(times) == len(self.autocall_triggers) == len(self.coupon_barriers):
            raise ValueError("one autocall trigger and one coupon barrier are needed per observation date.")
        if not np.isfinite(self.coupon) or self.coupon < 0:
            raise ValueError("coupon must be finite and non-negative.")
        if not all(x > 0 for x in self.autocall_triggers) or not all(x >= 0 for x in self.coupon_barriers):
            raise ValueError("autocall triggers must be positive and coupon barriers non-negative.")
        if not np.isfinite(self.strike) or self.strike <= 0:
            raise ValueError("strike must be finite and positive.")
        if not 0 < self.protection_barrier <= self.strike:
            raise ValueError("protection barrier must lie between 0 and the strike.")
        if self.monitoring not in MONITORING:
            raise ValueError(f"monitoring must be one of {MONITORING}.")

    @property
    def maturity(self):
        return self.times[-1]


def _schedule(maturity, frequency):
    count = round(maturity * frequency)
    if count < 1 or abs(count - maturity * frequency) > 1e-9:
        raise ValueError("maturity must contain a whole number of observation periods.")
    return np.arange(1, count + 1) / frequency


def reverse_convertible(maturity, coupon, barrier=1.0, monitoring="maturity", frequency=4, strike=1.0):
    """Guaranteed coupons, no early redemption. ``coupon`` is annual.

    ``barrier`` equal to the strike gives the plain reverse convertible: any
    finish below the strike is a loss.
    """
    times = _schedule(maturity, frequency)
    return Note(times, coupon / frequency, (NEVER,) * len(times), (0.0,) * len(times),
                barrier, monitoring, False, strike)


def _triggers(times, trigger, step_down, first_call):
    """Level at each date; ``step_down`` is the yearly decrease after the first call."""
    if first_call > times[-1] + 1e-9:
        raise ValueError("the first call date must not be later than maturity.")
    callable_ = times >= first_call - 1e-9
    start = times[callable_][0]
    return np.where(callable_, trigger - step_down * np.maximum(times - start, 0.0), NEVER)


def athena(maturity, coupon, barrier=0.6, trigger=1.0, step_down=0.0, first_call=1.0,
           monitoring="maturity", frequency=1):
    """Coupons accumulate and are only paid, all at once, when the note is called."""
    times = _schedule(maturity, frequency)
    levels = _triggers(times, trigger, step_down, first_call)
    return Note(times, coupon / frequency, levels, levels, barrier, monitoring, True)


def phoenix(maturity, coupon, barrier=0.6, coupon_barrier=0.7, trigger=1.0, step_down=0.0,
            first_call=1.0, memory=True, monitoring="maturity", frequency=4):
    """Conditional coupons paid during the life, below the autocall trigger."""
    times = _schedule(maturity, frequency)
    return Note(times, coupon / frequency, _triggers(times, trigger, step_down, first_call),
                (coupon_barrier,) * len(times), barrier, monitoring, memory)


# ---------------------------------------------------------------------------
# 1. Closed form: the reverse convertible is a bond minus puts
# ---------------------------------------------------------------------------
def reverse_convertible_bs(note: Note, risk_free_rate, volatility, dividend_yield=0.0,
                           issuer_spread=0.0, spot=1.0):
    """Black-Scholes decomposition: ``price = bond + coupons - put``."""
    if any(np.isfinite(note.autocall_triggers)) or any(note.coupon_barriers):
        raise ValueError("the closed form needs guaranteed coupons and no autocall.")
    _validate_market(spot, risk_free_rate, volatility, dividend_yield, issuer_spread)
    strike, barrier, maturity = note.strike, note.protection_barrier, note.maturity
    market = dict(spot=spot, maturity=maturity, risk_free_rate=risk_free_rate,
                  volatility=volatility, dividend_yield=dividend_yield)
    if note.monitoring == "continuous":
        put = barrier_bs_price(strike=strike, barrier=barrier, **market)
    else:
        # Put struck at K paid only below H = put struck at H + (K - H) digital puts.
        put = black_scholes_price(strike=barrier, option_type="put", **market)
        if strike > barrier:
            put += digital_price(strike=barrier, payout=strike - barrier, option_type="put", **market)
    credit = np.exp(-issuer_spread * maturity)
    discount = np.exp(-(risk_free_rate + issuer_spread) * np.array(note.times))
    parts = {"bond": float(discount[-1]), "coupons": float(note.coupon * discount.sum()),
             "put": float(credit * put / strike)}
    return {"price": parts["bond"] + parts["coupons"] - parts["put"], **parts}


# ---------------------------------------------------------------------------
# 2. Finite differences
# ---------------------------------------------------------------------------
def _validate_market(spot, r, sigma, q, spread):
    if not np.all(np.isfinite(spot)) or np.any(np.asarray(spot) <= 0):
        raise ValueError("spot must be finite and strictly positive.")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("volatility must be finite and strictly positive.")
    if not np.all(np.isfinite([r, q, spread])):
        raise ValueError("rates, dividend yield and issuer spread must be finite.")


def _above(x, dx, level):
    """Share of each log-spot cell at or above ``level`` (smooths the jump)."""
    if level <= 0:
        return np.ones_like(x)
    if not np.isfinite(level):
        return np.zeros_like(x)
    return np.clip((x - np.log(level)) / dx + 0.5, 0.0, 1.0)


def _solve_grid(note, r, sigma, q, spread, surface, missed, grid_vol, space_steps, steps_per_year):
    """Today's value on the grid: (x, intact barrier, breached barrier).

    Column j of a memory note holds the value with j coupons missed so far; the
    columns are right up to ``missed``. Other notes have a single column.

    ``grid_vol`` only sets the width of the grid, so bumped prices share it.
    """
    continuous = note.monitoring == "continuous"
    top = max([note.strike, 1.0] + [x for x in note.autocall_triggers + note.coupon_barriers if np.isfinite(x)])
    width = 5.0 * grid_vol * np.sqrt(note.maturity) + 0.3
    low, high = np.log(min(note.protection_barrier, 1.0)) - width, np.log(top) + width
    dx = (high - low) / space_steps
    # One node sits exactly on the protection barrier.
    log_h = np.log(note.protection_barrier)
    below = int(np.ceil((log_h - low) / dx))
    x = log_h + dx * np.arange(-below, space_steps - below + 1)
    s = np.exp(x)
    ratio_low = (s[1] - s[0]) / (s[2] - s[1])
    ratio_high = (s[-1] - s[-2]) / (s[-2] - s[-3])

    def complete(inner):
        """Add both edges: the value is linear in the spot far away."""
        first = inner[0] + ratio_low * (inner[0] - inner[1])
        last = inner[-1] + ratio_high * (inner[-1] - inner[-2])
        return np.vstack([first, inner, last])

    def march(intact, breached, start, end):
        """Bring the values at ``end`` back to ``start``."""
        n = max(int(np.ceil((end - start) * steps_per_year)), 4)
        dt = (end - start) / n
        # Rannacher: implicit half steps after each discontinuity, then Crank-Nicolson.
        schedule = [(0.5 * dt, 1.0)] * 4 + [(dt, 0.5)] * (n - 2)
        now = end
        for step, theta in schedule:
            vol = sigma if surface is None else surface.local_vol(s[1:-1], now - 0.5 * step)
            half_var = 0.5 * np.broadcast_to(vol, (s.size - 2,)) ** 2
            drift = r - q - half_var
            down = half_var / dx**2 - drift / (2 * dx)
            up = half_var / dx**2 + drift / (2 * dx)
            diag = -2 * half_var / dx**2 - (r + spread)
            # Fold the linear edge conditions into the first and last rows.
            diag[0] += down[0] * (1 + ratio_low)
            up[0] -= down[0] * ratio_low
            diag[-1] += up[-1] * (1 + ratio_high)
            down[-1] -= up[-1] * ratio_high

            def right_side(v):
                inner = v[1:-1]
                out = (1.0 + (1 - theta) * step * diag)[:, None] * inner
                out[1:] += ((1 - theta) * step * down[1:])[:, None] * inner[:-1]
                out[:-1] += ((1 - theta) * step * up[:-1])[:, None] * inner[1:]
                return out

            bands = np.zeros((3, s.size - 2))
            bands[0, 1:] = -theta * step * up[:-1]
            bands[1] = 1.0 - theta * step * diag
            bands[2, :-1] = -theta * step * down[1:]
            breached = complete(solve_banded((1, 1), bands, right_side(breached)))
            if continuous:
                # At and below H the intact note has just become the breached one.
                rhs = right_side(intact)
                rhs[:below] = breached[1:below + 1]
                bands[1, :below] = 1.0
                bands[0, 1:below + 1] = 0.0
                bands[2, :below - 1] = 0.0
                intact = complete(solve_banded((1, 1), bands, rhs))
                intact[:below + 1] = breached[:below + 1]
            now -= step
        return (intact, breached) if continuous else (breached, breached)

    # Column j = value with j coupons missed so far (a single column without memory).
    count = len(note.times)
    columns = np.arange(missed + count + 1.0) if note.memory else np.zeros(1)
    due = note.coupon * (columns + 1.0)

    def observe(v, i):
        pays = _above(x, dx, note.coupon_barriers[i])[:, None]
        called = _above(x, dx, note.autocall_triggers[i])[:, None]
        after_coupon = v[:, :1]
        after_miss = np.hstack([v[:, 1:], v[:, -1:]]) if note.memory else v
        return pays * due + called + (1 - called) * (pays * after_coupon + (1 - pays) * after_miss)

    performance = np.minimum(s / note.strike, 1.0)
    called = _above(x, dx, note.autocall_triggers[-1])
    breached_redemption = called + (1 - called) * performance
    if continuous:
        intact_redemption = np.where(np.arange(s.size) <= below, breached_redemption, 1.0)
    else:
        safe = _above(x, dx, note.protection_barrier)
        breached_redemption = called + (1 - called) * (safe + (1 - safe) * performance)
        intact_redemption = breached_redemption
    coupon_now = _above(x, dx, note.coupon_barriers[-1])[:, None] * due
    intact = coupon_now + intact_redemption[:, None]
    breached = coupon_now + breached_redemption[:, None]
    for i in range(count - 1, -1, -1):
        intact, breached = march(intact, breached, note.times[i - 1] if i else 0.0, note.times[i])
        if i:
            intact, breached = observe(intact, i - 1), observe(breached, i - 1)
    return x, intact, breached


def note_pde(note: Note, risk_free_rate, volatility, dividend_yield=0.0, issuer_spread=0.0,
             spot=1.0, surface=None, breached=False, missed_coupons=0, greeks=False,
             space_steps=1000, steps_per_year=100):
    """Price, and Greeks on request, by finite differences.

    ``spot`` may be an array. ``surface`` is an object with ``local_vol(level,
    time)`` expressed in the same units as the note (initial level = 1), and
    ``shifted(size)`` for the vega; it replaces the constant volatility. ``breached`` says whether a continuously
    monitored barrier has already been touched, ``missed_coupons`` how many
    coupons a memory note still owes.
    Returns a float or an array, or a dict of them when ``greeks`` is true. The
    vega of a local volatility surface moves its ATM level, at constant skew.
    """
    _validate_market(spot, risk_free_rate, volatility, dividend_yield, issuer_spread)
    if missed_coupons < 0 or int(missed_coupons) != missed_coupons:
        raise ValueError("missed_coupons must be a non-negative integer.")
    log_spot = np.log(np.asarray(spot, dtype=float))

    grid_vol = volatility
    if surface is not None:
        grid_vol = max(volatility, float(surface.local_vol(note.protection_barrier, note.maturity)))

    def solve(r=risk_free_rate, sigma=volatility, spread=issuer_spread, surface=surface):
        x, intact, hit = _solve_grid(note, r, sigma, dividend_yield, spread, surface,
                                     int(missed_coupons), grid_vol, space_steps, steps_per_year)
        return x, (hit if breached else intact)[:, int(missed_coupons) if note.memory else 0]

    def read(x, values):
        result = np.interp(log_spot, x, values)
        return float(result) if result.ndim == 0 else result

    x, v = solve()
    price = read(x, v)
    if not greeks:
        return price
    dx, s = x[1] - x[0], np.exp(x)
    slope, curvature = np.zeros_like(v), np.zeros_like(v)
    slope[1:-1] = (v[2:] - v[:-2]) / (2 * dx)
    curvature[1:-1] = (v[2:] - 2 * v[1:-1] + v[:-2]) / dx**2

    def bumped(size, **kwargs):
        up, down = (read(*solve(**{k: f(sign * size) for k, f in kwargs.items()})) for sign in (1, -1))
        return (up - down) / (2 * size)

    move = {"sigma": lambda h: volatility + h}
    if surface is not None:
        move = {"surface": surface.shifted}
    result = {
        "price": price,
        "delta": read(x, slope / s),
        "gamma": read(x, (curvature - slope) / s**2),
        "vega": bumped(0.005, **move),
        "rho": bumped(0.0005, r=lambda h: risk_free_rate + h),
        "credit": bumped(0.0005, spread=lambda h: issuer_spread + h),
    }
    # The pricing equation gives theta without another (noisier) valuation.
    level = np.exp(log_spot)
    vol = volatility if surface is None else surface.local_vol(level, 0.0)
    theta = ((risk_free_rate + issuer_spread) * price
             - (risk_free_rate - dividend_yield) * level * result["delta"]
             - 0.5 * vol**2 * level**2 * result["gamma"])
    result["theta"] = float(theta) if np.ndim(theta) == 0 else theta
    return result


def fair_coupon(note: Note, target=1.0, **market):
    """Coupon per period that makes the note worth ``target``.

    ``1 - target`` is the margin kept by the seller. The price is linear in the
    coupon, so two valuations are enough.
    """
    without = note_pde(replace(note, coupon=0.0), **market)
    slope = note_pde(replace(note, coupon=1.0), **market) - without
    if slope < 1e-6:
        raise ValueError("the coupon is almost never paid: no fair coupon exists.")
    coupon = (target - without) / slope
    if coupon < 0:
        raise ValueError("the note is already worth more than the target without any coupon.")
    return coupon


# ---------------------------------------------------------------------------
# 3. Monte Carlo
# ---------------------------------------------------------------------------
def note_mc(note: Note, risk_free_rate, volatility, dividend_yield=0.0, issuer_spread=0.0,
            spot=1.0, surface=None, breached=False, missed_coupons=0,
            n_paths=100_000, steps_per_year=100, seed=42):
    """Monte Carlo price and outcome statistics (risk-neutral probabilities).

    Touches between two dates are drawn from the Brownian bridge: exact with a
    constant volatility, frozen over one step with a local volatility.

    Returns a dict: ``price``, ``standard_error``, ``call_probability`` (one per
    observation date; the last one is a redemption at maturity above the
    trigger), ``expected_life``, ``breach_probability``, ``loss_probability``,
    ``average_redemption_if_loss``, ``total_received``, ``life`` and ``loss`` (per
    path).
    """
    _validate_market(spot, risk_free_rate, volatility, dividend_yield, issuer_spread)
    if np.ndim(spot) != 0:
        raise ValueError("note_mc prices one spot at a time.")
    if n_paths < 1000 or steps_per_year < 1:
        raise ValueError("n_paths >= 1000 and steps_per_year >= 1 are required.")
    rng = np.random.default_rng(seed)
    half = (n_paths + 1) // 2
    n = 2 * half
    continuous = note.monitoring == "continuous"
    log_h, carry = np.log(note.protection_barrier), risk_free_rate - dividend_yield

    def observations():
        x = np.full(n, np.log(spot))
        hit = np.full(n, bool(breached) and continuous)
        if continuous:
            hit |= x <= log_h
        previous = 0.0
        for date in note.times:
            steps = 1 if surface is None else max(int(np.ceil((date - previous) * steps_per_year)), 1)
            dt = (date - previous) / steps
            for j in range(steps):
                z = rng.standard_normal(half)
                z = np.concatenate([z, -z])
                if surface is None:
                    variance = volatility**2 * dt
                else:
                    grid = np.linspace(x.min() - 1e-9, x.max() + 1e-9, 400)
                    variance = np.interp(x, grid, surface.local_vol(np.exp(grid), previous + (j + 0.5) * dt)) ** 2 * dt
                new = x + carry * dt - 0.5 * variance + np.sqrt(variance) * z
                if continuous:
                    gap = np.maximum(x - log_h, 0.0) * np.maximum(new - log_h, 0.0)
                    hit |= rng.random(n) < np.exp(-2.0 * gap / variance)
                x = new
            previous = date
            yield np.exp(x), hit

    return settle_note(note, observations(), n, risk_free_rate + issuer_spread, missed_coupons)


def settle_note(note: Note, observations, n_paths, discount_rate, missed_coupons=0):
    """Apply the term sheet to simulated paths.

    ``observations`` yields, for each date, the observed level and whether a
    continuously monitored barrier has been touched (one value per path). The
    second half of the paths must be the antithetic copy of the first half.
    """
    n, half = n_paths, n_paths // 2
    continuous = note.monitoring == "continuous"
    alive = np.ones(n, dtype=bool)
    missed = np.full(n, missed_coupons if note.memory else 0)
    value, received, life = np.zeros(n), np.zeros(n), np.full(n, note.maturity)
    call_probability = np.zeros(len(note.times))

    for i, (date, (level, hit)) in enumerate(zip(note.times, observations)):
        discount = np.exp(-discount_rate * date)
        pays = alive & (level >= note.coupon_barriers[i])
        flow = np.where(pays, note.coupon * (1 + missed), 0.0)
        if note.memory:
            missed = np.where(pays, 0, missed + 1)
        called = alive & (level >= note.autocall_triggers[i])
        call_probability[i] = called.mean()
        flow += called
        life[called] = date
        alive &= ~called
        if i == len(note.times) - 1:
            breach = hit if continuous else level < note.protection_barrier
            redemption = np.where(breach, np.minimum(level / note.strike, 1.0), 1.0)
            flow += np.where(alive, redemption, 0.0)
            loss = alive & (redemption < 1.0)
        value += discount * flow
        received += flow

    pairs = 0.5 * (value[:half] + value[half:])  # antithetic pairs are independent
    return {
        "price": float(pairs.mean()),
        "standard_error": float(pairs.std(ddof=1) / np.sqrt(half)),
        "call_probability": call_probability,
        "expected_life": float(life.mean()),
        "breach_probability": float((breach & alive).mean()),
        "loss_probability": float(loss.mean()),
        "average_redemption_if_loss": float(redemption[loss].mean()) if loss.any() else np.nan,
        "total_received": received,
        "life": life,
        "loss": loss,
    }
