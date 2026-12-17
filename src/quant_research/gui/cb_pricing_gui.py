
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from quant_research.gui.help_bubbles import HelpBubbles
from quant_research.pricing.convertible_bonds.pricing import price_convertible_bond
from quant_research.pricing.convertible_bonds.bond import price_fixed_rate_bond
from quant_research.pricing.convertible_bonds.binomial import price_convertible_bond_binomial
from quant_research.pricing.convertible_bonds.trinomial import price_convertible_bond_trinomial
from quant_research.pricing.convertible_bonds.pde import price_convertible_bond_pde


CB_PRICING_MODELS = ["Black-Scholes", "Binomial", "Trinomial", "PDE"]

CB_PARAM_FIELDS = [
    ("Spot Price", "spot", 100.0),
    ("Face Value", "face_value", 1000.0),
    ("Coupon Rate", "coupon_rate", 0.04),
    ("Maturity (years)", "maturity", 5.0),
    ("Risk-Free Rate", "risk_free_rate", 0.03),
    ("Credit Spread", "credit_spread", 0.02),
    ("Volatility", "volatility", 0.25),
    ("Conversion Ratio", "conversion_ratio", 8.0),
    ("Dividend Yield", "dividend_yield", 0.01),
    ("Coupon Frequency (per year)", "coupon_frequency", 2),
    ("Steps (tree / PDE grid)", "steps", 300),
    ("Time To Next Coupon (blank=auto)", "time_to_next_coupon", ""),
]


class CBPricingGUI:
    """
    GUI for convertible bond pricing with four models:

    - Black-Scholes: simplified European decomposition
      (straight bond + Black-Scholes conversion option). No early
      conversion.
    - Binomial, Trinomial, PDE: simplified Tsiveriotis-Fernandes-style
      models (cash component discounted at risk_free_rate +
      credit_spread, equity component discounted at risk_free_rate,
      early conversion allowed at every step, explicit coupon
      schedule).

    Black-Scholes is a genuinely different (simpler) model, not the
    continuous-time limit of the other three: it has no early
    conversion feature, so it will not converge to the same value as
    Binomial / Trinomial / PDE when their resolution increases.
    """

    def __init__(self, root):
        self.root = root
        self.root.title("Convertible Bonds — Pricing & Greeks")
        self.root.geometry("1300x900")

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.pricing_frame = ttk.Frame(self.notebook)
        self.comparison_frame = ttk.Frame(self.notebook)
        self.convergence_frame = ttk.Frame(self.notebook)

        self.notebook.add(self.pricing_frame, text="Single Model Pricing")
        self.notebook.add(self.comparison_frame, text="Model Comparison")
        self.notebook.add(self.convergence_frame, text="Convergence Analysis")

        self._setup_pricing_tab()
        self._setup_comparison_tab()
        self._setup_convergence_tab()
        HelpBubbles(root)

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _build_param_grid(self, parent):
        """Create the 12 CB parameter entry fields, 3 per row."""

        params = {}
        for i, (label, key, default) in enumerate(CB_PARAM_FIELDS):
            row = i // 3
            col = (i % 3) * 2

            ttk.Label(parent, text=label).grid(row=row, column=col, sticky=tk.W, padx=5, pady=5)
            params[key] = tk.StringVar(value=str(default))
            ttk.Entry(parent, textvariable=params[key], width=15).grid(
                row=row, column=col + 1, sticky=tk.W, padx=5, pady=5
            )

        return params, (len(CB_PARAM_FIELDS) - 1) // 3

    def _get_params_dict(self, params_dict):
        """Convert string parameters to float/int, handling the optional coupon field."""
        try:
            time_to_next_coupon_str = params_dict["time_to_next_coupon"].get().strip()

            return {
                "spot": float(params_dict["spot"].get()),
                "face_value": float(params_dict["face_value"].get()),
                "coupon_rate": float(params_dict["coupon_rate"].get()),
                "maturity": float(params_dict["maturity"].get()),
                "risk_free_rate": float(params_dict["risk_free_rate"].get()),
                "credit_spread": float(params_dict["credit_spread"].get()),
                "volatility": float(params_dict["volatility"].get()),
                "conversion_ratio": float(params_dict["conversion_ratio"].get()),
                "dividend_yield": float(params_dict["dividend_yield"].get()),
                "coupon_frequency": int(params_dict["coupon_frequency"].get()),
                "steps": int(params_dict["steps"].get()),
                "time_to_next_coupon": (
                    float(time_to_next_coupon_str) if time_to_next_coupon_str else None
                ),
            }
        except ValueError as e:
            messagebox.showerror("Input Error", f"Invalid input: {str(e)}")
            return None

    def _price_for_model(self, model, params):
        """
        Price with the given model and normalize the result dict.

        Black-Scholes returns bond_value / conversion_option_value;
        Binomial, Trinomial and PDE return cash_component_value /
        equity_component_value. Both are mapped to the same
        bond_or_cash_component / option_or_equity_component keys so
        the rest of the GUI can treat all four models uniformly.
        """

        if model == "Black-Scholes":
            result = price_convertible_bond(
                spot=params["spot"],
                face_value=params["face_value"],
                coupon_rate=params["coupon_rate"],
                maturity=params["maturity"],
                risk_free_rate=params["risk_free_rate"],
                credit_spread=params["credit_spread"],
                volatility=params["volatility"],
                conversion_ratio=params["conversion_ratio"],
                dividend_yield=params["dividend_yield"],
                coupon_frequency=params["coupon_frequency"],
            )
            return {
                "convertible_bond_value": result["convertible_bond_value"],
                "bond_or_cash_component": result["bond_value"],
                "option_or_equity_component": result["conversion_option_value"],
                "conversion_value": params["spot"] * params["conversion_ratio"],
                "conversion_price": result["conversion_price"],
            }

        common_kwargs = dict(
            spot=params["spot"],
            face_value=params["face_value"],
            coupon_rate=params["coupon_rate"],
            maturity=params["maturity"],
            risk_free_rate=params["risk_free_rate"],
            credit_spread=params["credit_spread"],
            volatility=params["volatility"],
            conversion_ratio=params["conversion_ratio"],
            dividend_yield=params["dividend_yield"],
            coupon_frequency=params["coupon_frequency"],
            time_to_next_coupon=params["time_to_next_coupon"],
        )

        if model == "Binomial":
            result = price_convertible_bond_binomial(**common_kwargs, steps=params["steps"])
        elif model == "Trinomial":
            result = price_convertible_bond_trinomial(**common_kwargs, steps=params["steps"])
        elif model == "PDE":
            result = price_convertible_bond_pde(
                **common_kwargs,
                space_steps=max(params["steps"], 100),
                time_steps=params["steps"],
            )
        else:
            raise ValueError(f"Unknown model: {model}")

        return {
            "convertible_bond_value": result["convertible_bond_value"],
            "bond_or_cash_component": result["cash_component_value"],
            "option_or_equity_component": result["equity_component_value"],
            "conversion_value": result["conversion_value"],
            "conversion_price": result["conversion_price"],
        }

    def _compute_cb_metrics(self, price, params):
        """
        Standard convertible-bond market metrics, built on top of the
        normalized price dict returned by _price_for_model.

        Bond Floor is the value of the straight bond alone (no
        conversion option at all), computed once, independently of
        the selected pricing model -- it is the same reference
        regardless of whether BS, Binomial, Trinomial or PDE is used.

        Conventions
        -----------
        Parity: conversion_ratio * spot, i.e. the immediate value of
            converting right now (also called "conversion value").
        Moneyness: spot / conversion_price * 100 (100% = at the money).
            Numerically identical to Parity(%) under these definitions,
            shown separately because both are standard CB desk metrics.
        Conversion Premium (%): how much more expensive the CB is than
            buying the shares outright via conversion today.
        Bond Floor Ratio (%): fraction of the CB's current value that
            is attributable to the bond floor (higher = more bond-like).
        """

        face_value = params["face_value"]
        spot = params["spot"]
        cb_value = price["convertible_bond_value"]
        parity = price["conversion_value"]
        conversion_price = price["conversion_price"]

        try:
            bond_floor = price_fixed_rate_bond(
                face_value=face_value,
                coupon_rate=params["coupon_rate"],
                maturity=params["maturity"],
                risk_free_rate=params["risk_free_rate"],
                credit_spread=params["credit_spread"],
                coupon_frequency=params["coupon_frequency"],
            )
        except ValueError:
            # e.g. maturity is not a whole number of coupon periods:
            # the Bond Floor reference is unavailable, but the rest of
            # the pricing (Binomial/Trinomial/PDE support irregular
            # first coupons) can still proceed.
            bond_floor = None

        metrics = {
            "bond_floor": bond_floor,
            "parity": parity,
            "parity_pct": parity / face_value * 100.0,
            "moneyness": spot / conversion_price * 100.0,
            "premium_over_parity": cb_value - parity,
            "conversion_premium_pct": (
                (cb_value - parity) / parity * 100.0 if parity > 0 else None
            ),
        }

        if bond_floor is not None and bond_floor > 0:
            metrics["premium_over_bond_floor_pct"] = (
                (cb_value - bond_floor) / bond_floor * 100.0
            )
            metrics["bond_floor_ratio_pct"] = bond_floor / cb_value * 100.0
        else:
            metrics["premium_over_bond_floor_pct"] = None
            metrics["bond_floor_ratio_pct"] = None

        return metrics

    @staticmethod
    def _format_metric(value, suffix=""):
        return f"{value:.4f}{suffix}" if value is not None else "N/A"

    # ------------------------------------------------------------------
    # Tab 1: Single Model Pricing
    # ------------------------------------------------------------------

    def _setup_pricing_tab(self):
        input_frame = ttk.LabelFrame(self.pricing_frame, text="Convertible Bond Parameters")
        input_frame.pack(padx=10, pady=10, fill=tk.BOTH)

        self.params, last_row = self._build_param_grid(input_frame)

        model_row = last_row + 1
        ttk.Label(input_frame, text="Pricing Model").grid(
            row=model_row, column=0, sticky=tk.W, padx=5, pady=5
        )
        self.model = tk.StringVar(value="Black-Scholes")
        ttk.Combobox(
            input_frame, textvariable=self.model, values=CB_PRICING_MODELS,
            width=14, state="readonly",
        ).grid(row=model_row, column=1, sticky=tk.W, padx=5, pady=5)

        ttk.Button(input_frame, text="Calculate Price",
                   command=self._calculate_single_price).grid(
            row=model_row, column=2, columnspan=2, pady=10, sticky=tk.W
        )

        # Bottom area split in two: Results (left) | Greeks (right)
        bottom_pane = ttk.PanedWindow(self.pricing_frame, orient=tk.HORIZONTAL)
        bottom_pane.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

        results_frame = ttk.LabelFrame(bottom_pane, text="Results")
        self.results_text = tk.Text(results_frame, height=20, width=70, state=tk.DISABLED)
        self.results_text.pack(padx=5, pady=5, fill=tk.BOTH, expand=True)
        bottom_pane.add(results_frame, weight=1)

        greeks_frame = ttk.LabelFrame(bottom_pane, text="Greeks")
        bottom_pane.add(greeks_frame, weight=2)

        greeks_button_bar = ttk.Frame(greeks_frame)
        greeks_button_bar.pack(fill=tk.X, padx=5, pady=5)

        ttk.Button(greeks_button_bar, text="GREEKS",
                   command=self._calculate_greeks_tab).pack(side=tk.LEFT)

        self.greeks_status_label = ttk.Label(greeks_button_bar, text="")
        self.greeks_status_label.pack(side=tk.LEFT, padx=10)

        self.greeks_text = tk.Text(greeks_frame, height=8, state=tk.DISABLED)
        self.greeks_text.pack(fill=tk.X, padx=5, pady=(0, 5))

        self.greeks_notebook = ttk.Notebook(greeks_frame)
        self.greeks_notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=(0, 5))

        self.price_parity_tab_frame = ttk.Frame(self.greeks_notebook)
        self.delta_tab_frame = ttk.Frame(self.greeks_notebook)
        self.gamma_tab_frame = ttk.Frame(self.greeks_notebook)
        self.vega_tab_frame = ttk.Frame(self.greeks_notebook)
        self.theta_tab_frame = ttk.Frame(self.greeks_notebook)
        self.rho_tab_frame = ttk.Frame(self.greeks_notebook)
        self.cs01_tab_frame = ttk.Frame(self.greeks_notebook)

        self.greeks_notebook.add(self.price_parity_tab_frame, text="Price & Parity")
        self.greeks_notebook.add(self.delta_tab_frame, text="Delta")
        self.greeks_notebook.add(self.gamma_tab_frame, text="Gamma")
        self.greeks_notebook.add(self.vega_tab_frame, text="Vega")
        self.greeks_notebook.add(self.theta_tab_frame, text="Theta")
        self.greeks_notebook.add(self.rho_tab_frame, text="Rho")
        self.greeks_notebook.add(self.cs01_tab_frame, text="CS01")

    def _calculate_single_price(self):
        params = self._get_params_dict(self.params)
        if params is None:
            return

        try:
            model = self.model.get()
            price = self._price_for_model(model, params)
            metrics = self._compute_cb_metrics(price, params)

            premium_over_bond_floor = (
                price["convertible_bond_value"] - metrics["bond_floor"]
                if metrics["bond_floor"] is not None
                else None
            )

            self.results_text.config(state=tk.NORMAL)
            self.results_text.delete(1.0, tk.END)

            results = f"""
CONVERTIBLE BOND PRICING RESULTS

Model: {model}

PARAMETERS:
  Spot Price:          {params['spot']:.4f}
  Face Value:          {params['face_value']:.4f}
  Coupon Rate:         {params['coupon_rate']:.4f} ({params['coupon_rate']*100:.2f}%)
  Maturity (years):    {params['maturity']:.4f}
  Risk-Free Rate:      {params['risk_free_rate']:.4f} ({params['risk_free_rate']*100:.2f}%)
  Credit Spread:       {params['credit_spread']:.4f} ({params['credit_spread']*100:.2f}%)
  Volatility:          {params['volatility']:.4f} ({params['volatility']*100:.2f}%)
  Conversion Ratio:    {params['conversion_ratio']:.4f}
  Dividend Yield:      {params['dividend_yield']:.4f} ({params['dividend_yield']*100:.2f}%)
  Coupon Frequency:    {params['coupon_frequency']} / year
  Steps:               {params['steps']}

RESULTS:
  Convertible Bond Value:         {price['convertible_bond_value']:.4f}
  Bond / Cash Component:          {price['bond_or_cash_component']:.4f}
  Option / Equity Component:      {price['option_or_equity_component']:.4f}
  Conversion Value (CR x Spot):   {price['conversion_value']:.4f}
  Conversion Price (F / CR):      {price['conversion_price']:.4f}
  Premium over Conversion Value:  {price['convertible_bond_value'] - price['conversion_value']:.4f}

MARKET METRICS:
  Bond Floor:                     {self._format_metric(metrics['bond_floor'])}
  Premium over Bond Floor (%):    {self._format_metric(metrics['premium_over_bond_floor_pct'], '%')}
  Bond Floor Ratio (%):           {self._format_metric(metrics['bond_floor_ratio_pct'], '%')}
  Parity:                         {self._format_metric(metrics['parity'])}
  Parity (%):                     {self._format_metric(metrics['parity_pct'], '%')}
  Moneyness:                      {self._format_metric(metrics['moneyness'], '%')}
  Conversion Premium (%):         {self._format_metric(metrics['conversion_premium_pct'], '%')}
  Premium over Parity:            {self._format_metric(metrics['premium_over_parity'])}

            """

            self.results_text.insert(tk.END, results.strip())
            self.results_text.config(state=tk.DISABLED)

        except Exception as e:
            messagebox.showerror("Calculation Error", f"Error calculating price: {str(e)}")

    def _compute_greeks(self, model, params):
        """
        Compute price and Greeks at a single point by central finite
        differences ("bump and reprice") on the convertible bond value,
        for whichever of the four models is selected.

        The spot bump is kept wider than the model's own discretization
        scale (~ spot * vol * sqrt(dt)) so that Gamma captures the true
        curvature rather than tree / grid discretization noise, the
        same approach used in the vanilla option pricing GUI.

        CS01 follows the convention already used in
        quant_research.pricing.convertible_bonds.greeks: the signed
        price change for a +1 basis point credit spread bump (one-sided,
        not centered).
        """

        def price_at(**overrides):
            p = dict(params)
            p.update(overrides)
            return self._price_for_model(model, p)["convertible_bond_value"]

        spot = params["spot"]
        volatility = params["volatility"]
        risk_free_rate = params["risk_free_rate"]
        maturity = params["maturity"]
        credit_spread = params["credit_spread"]
        steps = max(params["steps"], 1)

        dt = maturity / steps
        h_spot = max(spot * volatility * np.sqrt(dt) * 2.0, spot * 0.01, 1e-3)
        h_vol = max(volatility * 0.01, 1e-4)
        h_rate = 1e-4
        h_time = max(maturity * 0.01, 1e-4)
        credit_spread_bump = 0.0001  # 1 basis point

        price_0 = price_at()

        price_up_s = price_at(spot=spot + h_spot)
        price_down_s = price_at(spot=max(spot - h_spot, 1e-6))
        delta = (price_up_s - price_down_s) / (2 * h_spot)
        gamma = (price_up_s - 2 * price_0 + price_down_s) / (h_spot**2)

        price_up_vol = price_at(volatility=volatility + h_vol)
        price_down_vol = price_at(volatility=max(volatility - h_vol, 1e-6))
        vega = (price_up_vol - price_down_vol) / (2 * h_vol)

        price_up_rate = price_at(risk_free_rate=risk_free_rate + h_rate)
        price_down_rate = price_at(risk_free_rate=risk_free_rate - h_rate)
        rho = (price_up_rate - price_down_rate) / (2 * h_rate)

        price_up_credit = price_at(credit_spread=credit_spread + credit_spread_bump)
        cs01 = price_up_credit - price_0

        # Theta is the decay per calendar year, i.e. -dPrice/dMaturity,
        # estimated with a one-sided BACKWARD difference (less time to
        # maturity = time passing forward).
        #
        # Two pitfalls had to be avoided here:
        # 1. A *symmetric* bump straddles a genuine discontinuity
        #    whenever maturity itself is an exact multiple of the
        #    coupon period (e.g. a 5-year bond with semi-annual
        #    coupons) -- a very common case for real convertible
        #    bonds, not an edge case. Stepping backward only avoids
        #    ever crossing that boundary.
        # 2. Simply reducing `maturity` while leaving
        #    `time_to_next_coupon` at its default silently RESCALES
        #    the whole coupon schedule closer in time (every coupon
        #    gets discounted less), instead of properly "aging" the
        #    bond by one day/year. Both maturity and time_to_next_coupon
        #    must be shifted together to represent true time decay.
        coupon_period = 1.0 / params["coupon_frequency"]

        if model == "Black-Scholes":
            # No time_to_next_coupon parameter, and the implicit coupon
            # schedule must stay a whole number of periods: a full-period
            # step ages maturity and the coupon schedule together.
            if maturity > coupon_period:
                price_down_t = price_at(maturity=maturity - coupon_period)
                theta = (price_down_t - price_0) / coupon_period
            else:
                price_up_t = price_at(maturity=maturity + coupon_period)
                theta = -(price_up_t - price_0) / coupon_period
        else:
            original_ttnc = (
                params["time_to_next_coupon"]
                if params["time_to_next_coupon"] is not None
                else coupon_period
            )
            aged_ttnc = original_ttnc - h_time
            if aged_ttnc <= 0:
                # The next coupon would already have been paid by this
                # point; roll forward to the following one, as a real
                # coupon date passing would.
                aged_ttnc += coupon_period

            price_down_t = price_at(
                maturity=max(maturity - h_time, 1e-6),
                time_to_next_coupon=aged_ttnc,
            )
            theta = (price_down_t - price_0) / h_time

        return {
            "price": price_0,
            "delta": delta,
            "gamma": gamma,
            "vega": vega,
            "theta": theta,
            "rho": rho,
            "cs01": cs01,
        }

    def _plot_greek_profile(self, frame, x_values, series, current_spot, title, ylabel):
        """Draw a line plot (one or more series) into a given tab frame."""

        for widget in frame.winfo_children():
            widget.destroy()

        fig = Figure(figsize=(7, 5), dpi=100, layout="constrained")
        ax = fig.add_subplot(111)

        for label, y_values, style in series:
            ax.plot(x_values, y_values, style, label=label, linewidth=2)

        ax.axvline(x=current_spot, color="gray", linestyle=":", linewidth=1.5,
                   label="Current Spot")
        ax.set_xlabel("Spot Price", fontsize=10, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def _calculate_greeks_tab(self):
        """Compute the Greeks and refresh the numeric summary and the profile plots."""

        params = self._get_params_dict(self.params)
        if params is None:
            return

        model = self.model.get()

        self.greeks_status_label.config(text="Computing...")
        self.root.config(cursor="watch")
        self.root.update()

        try:
            spot = params["spot"]
            conversion_price = self._price_for_model(model, params)["conversion_price"]

            point_greeks = self._compute_greeks(model, params)

            self.greeks_text.config(state=tk.NORMAL)
            self.greeks_text.delete(1.0, tk.END)
            summary = f"""Model: {model}

Price:  {point_greeks['price']:>12.4f}
Delta:  {point_greeks['delta']:>12.4f}
Gamma:  {point_greeks['gamma']:>12.4f}
Vega:   {point_greeks['vega']:>12.4f}
Theta:  {point_greeks['theta']:>12.4f}
Rho:    {point_greeks['rho']:>12.4f}
CS01:   {point_greeks['cs01']:>12.4f}
"""
            self.greeks_text.insert(tk.END, summary)
            self.greeks_text.config(state=tk.DISABLED)

            low = max(0.4 * min(spot, conversion_price), 0.01)
            high = 1.8 * max(spot, conversion_price)
            spot_grid = np.linspace(low, high, 31)

            parity_profile = params["conversion_ratio"] * spot_grid

            price_profile, delta_profile, gamma_profile = [], [], []
            vega_profile, theta_profile, rho_profile, cs01_profile = [], [], [], []

            for s in spot_grid:
                p = dict(params)
                p["spot"] = float(s)
                g = self._compute_greeks(model, p)
                price_profile.append(g["price"])
                delta_profile.append(g["delta"])
                gamma_profile.append(g["gamma"])
                vega_profile.append(g["vega"])
                theta_profile.append(g["theta"])
                rho_profile.append(g["rho"])
                cs01_profile.append(g["cs01"])

            self._plot_greek_profile(
                self.price_parity_tab_frame, spot_grid,
                [
                    ("Parity (CR x Spot)", parity_profile, "--"),
                    ("CB price", price_profile, "-"),
                ],
                spot, "CB Price & Parity vs Spot", "Value",
            )
            self._plot_greek_profile(
                self.delta_tab_frame, spot_grid,
                [("Delta", delta_profile, "-")],
                spot, "Delta vs Spot", "Delta",
            )
            self._plot_greek_profile(
                self.gamma_tab_frame, spot_grid,
                [("Gamma", gamma_profile, "-")],
                spot, "Gamma vs Spot", "Gamma",
            )
            self._plot_greek_profile(
                self.vega_tab_frame, spot_grid,
                [("Vega", vega_profile, "-")],
                spot, "Vega vs Spot", "Vega",
            )
            self._plot_greek_profile(
                self.theta_tab_frame, spot_grid,
                [("Theta", theta_profile, "-")],
                spot, "Theta vs Spot", "Theta",
            )
            self._plot_greek_profile(
                self.rho_tab_frame, spot_grid,
                [("Rho", rho_profile, "-")],
                spot, "Rho vs Spot", "Rho",
            )
            self._plot_greek_profile(
                self.cs01_tab_frame, spot_grid,
                [("CS01", cs01_profile, "-")],
                spot, "CS01 vs Spot", "CS01 (per 1bp)",
            )

            self.greeks_status_label.config(text="")

        except Exception as e:
            self.greeks_status_label.config(text="")
            messagebox.showerror("Greeks Error", f"Error calculating Greeks: {str(e)}")
        finally:
            self.root.config(cursor="")

    # ------------------------------------------------------------------
    # Tab 2: Model Comparison
    # ------------------------------------------------------------------

    def _setup_comparison_tab(self):
        input_frame = ttk.LabelFrame(self.comparison_frame, text="Comparison Parameters")
        input_frame.pack(padx=10, pady=10, fill=tk.BOTH)

        self.comp_params, last_row = self._build_param_grid(input_frame)

        ttk.Button(input_frame, text="Compare Models",
                   command=self._compare_models).grid(
            row=last_row + 1, column=0, columnspan=2, pady=10, sticky=tk.W
        )

        self.canvas_frame = ttk.LabelFrame(self.comparison_frame, text="Price Comparison")
        self.canvas_frame.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

    def _compare_models(self):
        params = self._get_params_dict(self.comp_params)
        if params is None:
            return

        try:
            prices = [self._price_for_model(m, params) for m in CB_PRICING_MODELS]
            cb_values = [p["convertible_bond_value"] for p in prices]
            colors = ["tab:blue", "tab:green", "tab:red", "tab:purple"]

            fig = Figure(figsize=(10, 6), dpi=100, layout="constrained")
            ax = fig.add_subplot(111)

            bars = ax.bar(CB_PRICING_MODELS, cb_values, color=colors, alpha=0.8,
                           edgecolor="black", linewidth=1.5)
            for bar, price in zip(bars, cb_values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{price:.2f}",
                        ha="center", va="bottom", fontsize=11, fontweight="bold")

            ax.set_ylabel("Convertible bond price")
            ax.set_title(
                "Convertible bond price comparison\n"
                f"Spot={params['spot']:.1f}, Conv. Ratio={params['conversion_ratio']:.1f}, "
                f"Vol={params['volatility']*100:.0f}%, Credit Spread={params['credit_spread']*100:.1f}%"
            )
            ax.grid(axis="y", alpha=0.3)
            ax.margins(y=0.12)

            metrics = self._compute_cb_metrics(prices[0], params)
            if metrics["bond_floor"] is not None:
                ax.axhline(metrics["bond_floor"], color="black", linestyle="--",
                           linewidth=1.5, label=f"Bond Floor ({metrics['bond_floor']:.2f})")
            ax.axhline(metrics["parity"], color="gray", linestyle=":",
                       linewidth=1.5, label=f"Parity ({metrics['parity']:.2f})")
            ax.legend(fontsize=9)

            for widget in self.canvas_frame.winfo_children():
                widget.destroy()

            canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

            tree_values = cb_values[1:]  # Binomial, Trinomial, PDE
            stats_text = f"""
Comparison Statistics:
  Black-Scholes (no early conversion):     {cb_values[0]:.4f}
  Binomial / Trinomial / PDE average:      {np.mean(tree_values):.4f}
  Max difference among Binomial/Trinomial/PDE: {max(tree_values) - min(tree_values):.4f}

Note: Black-Scholes is a different (simpler) model, not the limit of the
other three -- it has no early-conversion feature, so it is expected to
differ systematically, not just by discretization error.
            """
            stats_label = ttk.Label(self.canvas_frame, text=stats_text, justify=tk.LEFT)
            stats_label.pack(side=tk.BOTTOM, pady=5, before=canvas.get_tk_widget())

        except Exception as e:
            messagebox.showerror("Comparison Error", f"Error comparing models: {str(e)}")

    # ------------------------------------------------------------------
    # Tab 3: Convergence Analysis
    # ------------------------------------------------------------------

    def _setup_convergence_tab(self):
        input_frame = ttk.LabelFrame(self.convergence_frame, text="Convergence Analysis Parameters")
        input_frame.pack(padx=10, pady=10, fill=tk.BOTH)

        self.conv_params, last_row = self._build_param_grid(input_frame)
        # "steps" field in this tab acts as the maximum resolution to sweep up to.

        ttk.Button(input_frame, text="Analyze Convergence",
                   command=self._analyze_convergence).grid(
            row=last_row + 1, column=0, columnspan=2, pady=10, sticky=tk.W
        )

        self.conv_canvas_frame = ttk.LabelFrame(self.convergence_frame, text="Convergence Plot")
        self.conv_canvas_frame.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

    def _analyze_convergence(self):
        """
        Binomial, Trinomial and PDE all solve the same (simplified
        Tsiveriotis-Fernandes) model, so they should converge to each
        other as resolution increases. Black-Scholes is excluded: it
        is a different model (no early conversion), not a reference
        these three converge toward.
        """

        params = self._get_params_dict(self.conv_params)
        if params is None:
            return

        try:
            max_steps = params["steps"]
            steps_range = np.unique(np.linspace(20, max_steps, 30, dtype=int))

            binomial_prices, trinomial_prices, pde_prices = [], [], []

            for n in steps_range:
                p = dict(params)
                p["steps"] = int(n)
                binomial_prices.append(self._price_for_model("Binomial", p)["convertible_bond_value"])
                trinomial_prices.append(self._price_for_model("Trinomial", p)["convertible_bond_value"])
                pde_prices.append(self._price_for_model("PDE", p)["convertible_bond_value"])

            reference = binomial_prices[-1]
            binomial_errors = [abs(p - reference) for p in binomial_prices]
            trinomial_errors = [abs(p - reference) for p in trinomial_prices]
            pde_errors = [abs(p - reference) for p in pde_prices]

            fig = Figure(figsize=(12, 6), dpi=100, layout="constrained")

            ax1 = fig.add_subplot(121)
            ax1.plot(steps_range, binomial_prices, "o-", markersize=3, linewidth=1, label="Binomial")
            ax1.plot(steps_range, trinomial_prices, "s-", markersize=3, linewidth=1, label="Trinomial")
            ax1.plot(steps_range, pde_prices, "^-", markersize=3, linewidth=1, label="PDE")
            ax1.set_xlabel("Steps / grid resolution")
            ax1.set_ylabel("Convertible bond price")
            ax1.set_title("Price vs resolution")
            ax1.legend()
            ax1.grid(alpha=0.3)

            ax2 = fig.add_subplot(122)
            ax2.semilogy(steps_range, binomial_errors, "o-", markersize=3, linewidth=1, label="Binomial")
            ax2.semilogy(steps_range, trinomial_errors, "s-", markersize=3, linewidth=1, label="Trinomial")
            ax2.semilogy(steps_range, pde_errors, "^-", markersize=3, linewidth=1, label="PDE")
            ax2.set_xlabel("Steps / grid resolution")
            ax2.set_ylabel("Abs. diff vs Binomial @ max steps (log)")
            ax2.set_title("Convergence toward each other")
            ax2.legend()
            ax2.grid(alpha=0.3, which="both")

            fig.suptitle(
                "Binomial / Trinomial / PDE converge to each other "
                "(Black-Scholes excluded -- different model)"
            )

            for widget in self.conv_canvas_frame.winfo_children():
                widget.destroy()

            canvas = FigureCanvasTkAgg(fig, master=self.conv_canvas_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        except Exception as e:
            messagebox.showerror("Convergence Error", f"Error analyzing convergence: {str(e)}")


if __name__ == "__main__":
    root = tk.Tk()
    app = CBPricingGUI(root)
    root.mainloop()
