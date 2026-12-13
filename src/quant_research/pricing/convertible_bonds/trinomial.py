
import numpy as np

from quant_research.pricing.engines.trinomial_tree import (
    build_trinomial_tree,
)


def price_convertible_bond_trinomial(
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
    steps: int = 500,
    time_to_next_coupon: float | None = None,
) -> dict[str, float]:
    """
    Price an American-style convertible bond using a Kamrad-Ritchken
    trinomial tree.

    Simplified Tsiveriotis-Fernandes-inspired framework:
    - Cash component discounted at risk_free_rate + credit_spread.
    - Equity component discounted at risk_free_rate.
    - Early conversion is allowed at every tree node.

    This mirrors price_convertible_bond_binomial, replacing the CRR
    binomial tree with the trinomial tree used elsewhere in this
    package (quant_research.pricing.engines.trinomial_tree), as a
    second, independent numerical cross-check of the same model.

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
    Coupon dates are mapped to the nearest tree step (tree depth
    from the root). This introduces a discretization approximation.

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

    if (
        isinstance(steps, (bool, np.bool_))
        or not isinstance(steps, (int, np.integer))
        or steps <= 0
    ):
        raise ValueError("Steps must be a positive integer.")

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

    # Build the shared trinomial tree
    tree = build_trinomial_tree(
        spot=spot,
        maturity=maturity,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        dividend_yield=dividend_yield,
        steps=steps,
    )

    dt = tree.dt

    # Build coupon payment schedule.
    # The final coupon is included in the maturity redemption.
    coupon_times = []

    coupon_time = float(time_to_next_coupon)

    tolerance = 1e-10

    while coupon_time < maturity - tolerance:
        coupon_times.append(coupon_time)
        coupon_time += coupon_period

    # Map coupon dates to the nearest tree step (depth from the root).
    coupon_steps = []

    for payment_time in coupon_times:
        coupon_step = int(round(payment_time / dt))

        if coupon_step <= 0 or coupon_step >= steps:
            raise ValueError(
                "A coupon date cannot be mapped to a valid "
                "intermediate tree step."
            )

        coupon_steps.append(coupon_step)

    # Avoid multiple coupons being mapped to the same tree step.
    if len(set(coupon_steps)) != len(coupon_steps):
        raise ValueError(
            "Coupon dates map to duplicate tree steps. "
            "Increase the number of steps."
        )

    coupon_steps_set = set(coupon_steps)

    # Different discount factors for the two components
    discount_cash = np.exp(
        -(risk_free_rate + credit_spread) * dt
    )

    discount_equity = tree.discount_factor

    probability_up = tree.probability_up
    probability_middle = tree.probability_middle
    probability_down = tree.probability_down

    # Terminal stock prices (2*steps + 1 nodes)
    terminal_stock_prices = tree.stock_prices_at_step(steps)

    # Terminal conversion and redemption values
    conversion_values = (
        conversion_ratio * terminal_stock_prices
    )

    redemption_value = face_value + coupon_payment

    convert_at_maturity = (
        conversion_values > redemption_value
    )

    cash_values = np.where(
        convert_at_maturity,
        0.0,
        redemption_value,
    )

    equity_values = np.where(
        convert_at_maturity,
        conversion_values,
        0.0,
    )

    # Backward induction.
    #
    # At `step`, node j (j = -step, ..., step) has array position
    # i = j + step. Its three successors at step+1 (down, mid, up)
    # sit at positions i, i+1, i+2 of the step+1 array.
    for step in range(steps - 1, -1, -1):

        expected_cash = (
            probability_down * cash_values[:-2]
            + probability_middle * cash_values[1:-1]
            + probability_up * cash_values[2:]
        )

        expected_equity = (
            probability_down * equity_values[:-2]
            + probability_middle * equity_values[1:-1]
            + probability_up * equity_values[2:]
        )

        continuation_cash = (
            discount_cash * expected_cash
        )

        continuation_equity = (
            discount_equity * expected_equity
        )

        # Add coupon at scheduled payment dates
        if step in coupon_steps_set:
            continuation_cash = (
                continuation_cash + coupon_payment
            )

        continuation_value = (
            continuation_cash + continuation_equity
        )

        # American conversion decision
        current_stock_prices = (
            tree.stock_prices_at_step(step)
        )

        current_conversion_value = (
            conversion_ratio * current_stock_prices
        )

        exercise_conversion = (
            current_conversion_value > continuation_value
        )

        # If converted, value becomes entirely equity
        current_cash_values = np.where(
            exercise_conversion,
            0.0,
            continuation_cash,
        )

        current_equity_values = np.where(
            exercise_conversion,
            current_conversion_value,
            continuation_equity,
        )

        cash_values = current_cash_values
        equity_values = current_equity_values

    # Initial valuation
    cash_component = float(cash_values[0])
    equity_component = float(equity_values[0])

    total_value = cash_component + equity_component

    conversion_value_today = (
        conversion_ratio * spot
    )

    conversion_price = (
        face_value / conversion_ratio
    )

    return {
        "convertible_bond_value": float(total_value),
        "cash_component_value": cash_component,
        "equity_component_value": equity_component,
        "conversion_value": float(conversion_value_today),
        "conversion_price": float(conversion_price),
        "conversion_ratio": float(conversion_ratio),
        "up_probability": float(probability_up),
        "tree_steps": float(steps),
        "coupon_payment": float(coupon_payment),
        "time_to_next_coupon": float(time_to_next_coupon),
        "number_of_intermediate_coupons": float(len(coupon_steps)),
    }
