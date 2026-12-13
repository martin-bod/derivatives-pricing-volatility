
import numpy as np
from scipy.linalg import solve_banded


def price_convertible_bond_pde(
    spot: float,
    face_value: float,
    coupon_rate: float,
    maturity: float,
    risk_free_rate: float,
    credit_spread: float,
    volatility: float,
    conversion_ratio: float,
    dividend_yield: float = 0.0,
    coupon_frequency: int = 2,
    space_steps: int = 200,
    time_steps: int = 200,
    time_to_next_coupon: float | None = None,
) -> dict[str, float]:
    """
    Price an American-style convertible bond using a Crank-Nicolson
    finite-difference scheme on a log-price grid.

    Simplified Tsiveriotis-Fernandes-inspired framework, mirroring
    price_convertible_bond_binomial and price_convertible_bond_trinomial:
    - Cash component discounted at risk_free_rate + credit_spread.
    - Equity component discounted at risk_free_rate.
    - Early conversion is allowed at every time step.

    The two components solve the same convection-diffusion PDE in
    x = ln(S) (see quant_research.pricing.vanilla.pde for the single
    -component vanilla version), differing only in their reaction
    term (-r for the equity component, -(r + credit_spread) for the
    cash component). At each time step:

    1. Both components are advanced one Crank-Nicolson step
       (independent tridiagonal solves).
    2. If this step falls on a coupon date, the coupon is added to
       the cash component.
    3. The combined value is floored at the conversion value
       (immediate conversion), with the floored amount reassigned
       entirely to the equity component -- the same early-conversion
       rule used by the tree-based models.

    Coupon schedule
    ---------------
    time_to_next_coupon represents the time remaining until
    the next coupon payment, expressed in years.

    If omitted, the next coupon is assumed to occur after
    one standard coupon period.

    Subsequent coupons are scheduled at regular intervals
    of 1 / coupon_frequency years.

    The final coupon is paid at maturity together with
    the redemption value.

    Notes
    -----
    Coupon dates are mapped to the nearest PDE time step. This
    introduces a discretization approximation, as for the tree models.

    Boundary conditions (Dirichlet) use simplified asymptotic values:
    deep out-of-the-money, the bond behaves like a pure non-convertible
    bond (cash component only); deep in-the-money, conversion is
    effectively certain (equity component only). The grid is made wide
    enough (several standard deviations) that this has a negligible
    effect on the price near the spot.

    This is a simplified TF-inspired implementation,
    not a complete Tsiveriotis-Fernandes model.
    """

    parameters = {
        "spot": spot,
        "face_value": face_value,
        "coupon_rate": coupon_rate,
        "maturity": maturity,
        "risk_free_rate": risk_free_rate,
        "credit_spread": credit_spread,
        "volatility": volatility,
        "conversion_ratio": conversion_ratio,
        "dividend_yield": dividend_yield,
    }

    for name, value in parameters.items():
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(
                value,
                (int, float, np.integer, np.floating),
            )
            or not np.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number.")

    if spot <= 0:
        raise ValueError("Spot must be strictly positive.")

    if face_value <= 0:
        raise ValueError("Face value must be strictly positive.")

    if coupon_rate < 0:
        raise ValueError("Coupon rate cannot be negative.")

    if maturity <= 0:
        raise ValueError("Maturity must be strictly positive.")

    if credit_spread < 0:
        raise ValueError("Credit spread cannot be negative.")

    if volatility <= 0:
        raise ValueError("Volatility must be strictly positive.")

    if conversion_ratio <= 0:
        raise ValueError("Conversion ratio must be strictly positive.")

    if (
        isinstance(coupon_frequency, (bool, np.bool_))
        or not isinstance(coupon_frequency, (int, np.integer))
        or coupon_frequency <= 0
    ):
        raise ValueError("Coupon frequency must be a positive integer.")

    for name, value in (("space_steps", space_steps), ("time_steps", time_steps)):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value <= 1
        ):
            raise ValueError(f"{name} must be an integer greater than 1.")

    # Coupon period
    coupon_period = 1.0 / coupon_frequency

    # Time remaining until the next coupon
    if time_to_next_coupon is None:
        time_to_next_coupon = coupon_period

    if (
        isinstance(time_to_next_coupon, (bool, np.bool_))
        or not isinstance(
            time_to_next_coupon,
            (int, float, np.integer, np.floating),
        )
        or not np.isfinite(time_to_next_coupon)
    ):
        raise ValueError(
            "time_to_next_coupon must be a finite number."
        )

    if time_to_next_coupon <= 0:
        raise ValueError(
            "time_to_next_coupon must be strictly positive."
        )

    if time_to_next_coupon > maturity:
        raise ValueError(
            "time_to_next_coupon cannot exceed maturity."
        )

    if time_to_next_coupon > coupon_period + 1e-10:
        raise ValueError(
            "time_to_next_coupon cannot exceed one coupon period."
        )

    # Coupon amount
    coupon_payment = (
        face_value * coupon_rate / coupon_frequency
    )

    dt = maturity / time_steps

    # Build coupon payment schedule (elapsed time from the pricing date).
    # The final coupon is included in the maturity redemption.
    coupon_times = []

    coupon_time = float(time_to_next_coupon)

    tolerance = 1e-10

    while coupon_time < maturity - tolerance:
        coupon_times.append(coupon_time)
        coupon_time += coupon_period

    # The PDE marches forward in tau = time to maturity remaining
    # (tau=0 at the step before the loop, tau=maturity once the loop
    # finishes). A coupon paid at elapsed time `payment_time` from the
    # pricing date corresponds to tau = maturity - payment_time, i.e.
    # to loop index `step` such that (step + 1) * dt = maturity - payment_time.
    n_steps_from_pricing_date = []

    for payment_time in coupon_times:
        n = int(round(payment_time / dt))

        if n <= 0 or n >= time_steps:
            raise ValueError(
                "A coupon date cannot be mapped to a valid "
                "intermediate time step."
            )

        n_steps_from_pricing_date.append(n)

    if len(set(n_steps_from_pricing_date)) != len(n_steps_from_pricing_date):
        raise ValueError(
            "Coupon dates map to duplicate time steps. "
            "Increase the number of time steps."
        )

    coupon_loop_steps = {
        time_steps - n - 1 for n in n_steps_from_pricing_date
    }

    sigma = volatility
    r = risk_free_rate
    q = dividend_yield
    r_cash = risk_free_rate + credit_spread

    # Grid in log-price, centered on ln(spot).
    x0 = np.log(spot)
    width = 8.0 * sigma * np.sqrt(maturity) + 1.0
    x_min = x0 - width
    x_max = x0 + width

    dx = (x_max - x_min) / space_steps

    x_grid = x_min + dx * np.arange(space_steps + 1)
    s_grid = np.exp(x_grid)

    conversion_values_grid = conversion_ratio * s_grid
    redemption_value = face_value + coupon_payment

    convert_at_maturity = conversion_values_grid > redemption_value

    cash_values = np.where(convert_at_maturity, 0.0, redemption_value)
    equity_values = np.where(convert_at_maturity, conversion_values_grid, 0.0)

    alpha = 0.5 * sigma**2
    beta = r - q - 0.5 * sigma**2

    coeff_down = alpha / dx**2 - beta / (2.0 * dx)  # multiplies V_{i-1}
    coeff_up = alpha / dx**2 + beta / (2.0 * dx)     # multiplies V_{i+1}

    n_interior = space_steps - 1

    def build_banded(reaction_rate: float) -> tuple[np.ndarray, float, float, float]:
        coeff_mid = -2.0 * alpha / dx**2 - reaction_rate

        lower = -0.5 * dt * coeff_down
        diag = 1.0 - 0.5 * dt * coeff_mid
        upper = -0.5 * dt * coeff_up

        banded = np.zeros((3, n_interior))
        banded[0, 1:] = upper
        banded[1, :] = diag
        banded[2, :-1] = lower

        return banded, lower, diag, upper

    banded_cash, lower_cash, _, upper_cash = build_banded(r_cash)
    banded_equity, lower_equity, _, upper_equity = build_banded(r)

    def crank_nicolson_step(
        values: np.ndarray,
        reaction_rate: float,
        banded: np.ndarray,
        lower: float,
        upper: float,
        v_min: float,
        v_max: float,
    ) -> np.ndarray:
        coeff_mid = -2.0 * alpha / dx**2 - reaction_rate

        rhs = (
            0.5 * dt * coeff_down * values[:-2]
            + (1.0 + 0.5 * dt * coeff_mid) * values[1:-1]
            + 0.5 * dt * coeff_up * values[2:]
        )

        rhs[0] -= lower * v_min
        rhs[-1] -= upper * v_max

        new_interior = solve_banded((1, 1), banded, rhs)

        new_values = np.empty_like(values)
        new_values[0] = v_min
        new_values[-1] = v_max
        new_values[1:-1] = new_interior

        return new_values

    for step in range(time_steps):
        tau = (step + 1) * dt

        # Deep out-of-the-money: behaves like a pure non-convertible
        # bond (cash component only, ignoring coupons still due within
        # this remaining tau -- negligible given the grid width).
        v_min_cash = redemption_value * np.exp(-r_cash * tau)
        v_min_equity = 0.0

        # Deep in-the-money: conversion is effectively certain.
        v_max_cash = 0.0
        v_max_equity = conversion_values_grid[-1]

        cash_values = crank_nicolson_step(
            cash_values, r_cash, banded_cash, lower_cash, upper_cash,
            v_min_cash, v_max_cash,
        )
        equity_values = crank_nicolson_step(
            equity_values, r, banded_equity, lower_equity, upper_equity,
            v_min_equity, v_max_equity,
        )

        if step in coupon_loop_steps:
            cash_values = cash_values + coupon_payment

        continuation_value = cash_values + equity_values
        exercise_conversion = conversion_values_grid > continuation_value

        cash_values = np.where(exercise_conversion, 0.0, cash_values)
        equity_values = np.where(
            exercise_conversion, conversion_values_grid, equity_values
        )

    cash_component = float(np.interp(x0, x_grid, cash_values))
    equity_component = float(np.interp(x0, x_grid, equity_values))

    total_value = cash_component + equity_component

    conversion_value_today = conversion_ratio * spot
    conversion_price = face_value / conversion_ratio

    return {
        "convertible_bond_value": float(total_value),
        "cash_component_value": cash_component,
        "equity_component_value": equity_component,
        "conversion_value": float(conversion_value_today),
        "conversion_price": float(conversion_price),
        "conversion_ratio": float(conversion_ratio),
        "coupon_payment": float(coupon_payment),
        "time_to_next_coupon": float(time_to_next_coupon),
        "number_of_intermediate_coupons": float(len(coupon_times)),
    }
