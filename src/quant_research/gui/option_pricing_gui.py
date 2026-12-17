
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from quant_research.gui.help_bubbles import HelpBubbles
from quant_research.pricing.vanilla.black_scholes import black_scholes_price
from quant_research.pricing.vanilla.binomial import binomial_option_price
from quant_research.pricing.vanilla.trinomial import trinomial_option_price
from quant_research.pricing.vanilla.monte_carlo import monte_carlo_option_price
from quant_research.pricing.vanilla.pde import pde_option_price
from quant_research.pricing.vanilla.greeks import black_scholes_greeks


PRICING_MODELS = ["Black-Scholes", "Binomial", "Trinomial", "Monte Carlo", "PDE"]


class OptionPricingGUI:
    """GUI for option pricing with Black-Scholes, Binomial, Trinomial,
    Monte Carlo (Longstaff-Schwartz for American) and PDE (Crank-Nicolson
    finite differences) pricing models."""

    def __init__(self, root):
        self.root = root
        self.root.title("Vanilla Options — Pricing & Greeks")
        self.root.geometry("1200x860")

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Create tabs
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

    def _setup_pricing_tab(self):
        """Setup single model pricing tab."""

        # Input frame
        input_frame = ttk.LabelFrame(self.pricing_frame, text="Option Parameters")
        input_frame.pack(padx=10, pady=10, fill=tk.BOTH)

        # Parameters
        self.params = {}
        param_names = [
            ("Spot Price", "spot", 100.0),
            ("Strike Price", "strike", 100.0),
            ("Maturity (years)", "maturity", 1.0),
            ("Risk-Free Rate", "risk_free_rate", 0.05),
            ("Volatility", "volatility", 0.2),
            ("Dividend Yield", "dividend_yield", 0.0),
            ("Steps (tree / PDE / MC time steps)", "steps", 100),
            ("MC Paths (Monte Carlo only)", "num_paths", 20000),
        ]

        for i, (label, key, default) in enumerate(param_names):
            row = i // 3
            col = (i % 3) * 2

            ttk.Label(input_frame, text=label).grid(row=row, column=col, sticky=tk.W, padx=5, pady=5)
            self.params[key] = tk.StringVar(value=str(default))
            ttk.Entry(input_frame, textvariable=self.params[key], width=15).grid(
                row=row, column=col+1, sticky=tk.W, padx=5, pady=5
            )

        # Option type and style
        row = 2
        col = 4
        ttk.Label(input_frame, text="Option Type").grid(row=row, column=col, sticky=tk.W, padx=5, pady=5)
        self.option_type = tk.StringVar(value="call")
        ttk.Combobox(input_frame, textvariable=self.option_type, values=["call", "put"],
                     width=12, state="readonly").grid(row=row, column=col+1, sticky=tk.W, padx=5, pady=5)

        row += 1
        ttk.Label(input_frame, text="Exercise Style").grid(row=row, column=col, sticky=tk.W, padx=5, pady=5)
        self.exercise_style = tk.StringVar(value="european")
        ttk.Combobox(input_frame, textvariable=self.exercise_style,
                     values=["european", "american"], width=12, state="readonly").grid(
                         row=row, column=col+1, sticky=tk.W, padx=5, pady=5
                     )

        # Model selection
        row += 1
        ttk.Label(input_frame, text="Pricing Model").grid(row=row, column=col, sticky=tk.W, padx=5, pady=5)
        self.model = tk.StringVar(value="Black-Scholes")
        ttk.Combobox(input_frame, textvariable=self.model,
                     values=PRICING_MODELS,
                     width=14, state="readonly").grid(row=row, column=col+1, sticky=tk.W, padx=5, pady=5)

        # Price button
        ttk.Button(input_frame, text="Calculate Price",
                   command=self._calculate_single_price).grid(row=5, column=4, columnspan=2, pady=10, sticky=tk.W)

        # Bottom area split in two: Results (left) | Greeks (right)
        bottom_pane = ttk.PanedWindow(self.pricing_frame, orient=tk.HORIZONTAL)
        bottom_pane.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

        # Left pane: numeric pricing results
        results_frame = ttk.LabelFrame(bottom_pane, text="Results")
        self.results_text = tk.Text(results_frame, height=20, width=50, state=tk.DISABLED)
        self.results_text.pack(padx=5, pady=5, fill=tk.BOTH, expand=True)
        bottom_pane.add(results_frame, weight=1)

        # Right pane: Greeks (button, numeric summary, graphs in sub-tabs)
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

        self.payoff_tab_frame = ttk.Frame(self.greeks_notebook)
        self.delta_tab_frame = ttk.Frame(self.greeks_notebook)
        self.gamma_tab_frame = ttk.Frame(self.greeks_notebook)
        self.vega_tab_frame = ttk.Frame(self.greeks_notebook)
        self.theta_tab_frame = ttk.Frame(self.greeks_notebook)
        self.rho_tab_frame = ttk.Frame(self.greeks_notebook)

        self.greeks_notebook.add(self.payoff_tab_frame, text="Payoff")
        self.greeks_notebook.add(self.delta_tab_frame, text="Delta")
        self.greeks_notebook.add(self.gamma_tab_frame, text="Gamma")
        self.greeks_notebook.add(self.vega_tab_frame, text="Vega")
        self.greeks_notebook.add(self.theta_tab_frame, text="Theta")
        self.greeks_notebook.add(self.rho_tab_frame, text="Rho")

    def _setup_comparison_tab(self):
        """Setup comparison tab."""

        input_frame = ttk.LabelFrame(self.comparison_frame, text="Comparison Parameters")
        input_frame.pack(padx=10, pady=10, fill=tk.BOTH)

        self.comp_params = {}
        param_names = [
            ("Spot Price", "spot", 100.0),
            ("Strike Price", "strike", 100.0),
            ("Maturity (years)", "maturity", 1.0),
            ("Risk-Free Rate", "risk_free_rate", 0.05),
            ("Volatility", "volatility", 0.2),
            ("Dividend Yield", "dividend_yield", 0.0),
            ("Steps (tree / PDE / MC time steps)", "steps", 100),
            ("MC Paths (Monte Carlo only)", "num_paths", 20000),
        ]

        for i, (label, key, default) in enumerate(param_names):
            row = i // 3
            col = (i % 3) * 2

            ttk.Label(input_frame, text=label).grid(row=row, column=col, sticky=tk.W, padx=5, pady=5)
            self.comp_params[key] = tk.StringVar(value=str(default))
            ttk.Entry(input_frame, textvariable=self.comp_params[key], width=15).grid(
                row=row, column=col+1, sticky=tk.W, padx=5, pady=5
            )

        # Option type
        row = 2
        col = 4
        ttk.Label(input_frame, text="Option Type").grid(row=row, column=col, sticky=tk.W, padx=5, pady=5)
        self.comp_option_type = tk.StringVar(value="call")
        ttk.Combobox(input_frame, textvariable=self.comp_option_type, values=["call", "put"],
                     width=12, state="readonly").grid(row=row, column=col+1, sticky=tk.W, padx=5, pady=5)

        row += 1
        ttk.Label(input_frame, text="Exercise Style").grid(row=row, column=col, sticky=tk.W, padx=5, pady=5)
        self.comp_exercise_style = tk.StringVar(value="european")
        ttk.Combobox(input_frame, textvariable=self.comp_exercise_style,
                     values=["european", "american"], width=12, state="readonly").grid(
                         row=row, column=col+1, sticky=tk.W, padx=5, pady=5
                     )

        ttk.Button(input_frame, text="Compare Models",
                   command=self._compare_models).grid(row=4, column=4, columnspan=2, pady=10, sticky=tk.W)

        # Canvas for plot
        self.canvas_frame = ttk.LabelFrame(self.comparison_frame, text="Price Comparison")
        self.canvas_frame.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

    def _setup_convergence_tab(self):
        """Setup convergence analysis tab."""

        input_frame = ttk.LabelFrame(self.convergence_frame, text="Convergence Analysis Parameters")
        input_frame.pack(padx=10, pady=10, fill=tk.BOTH)

        self.conv_params = {}
        param_names = [
            ("Spot Price", "spot", 100.0),
            ("Strike Price", "strike", 100.0),
            ("Maturity (years)", "maturity", 1.0),
            ("Risk-Free Rate", "risk_free_rate", 0.05),
            ("Volatility", "volatility", 0.2),
            ("Dividend Yield", "dividend_yield", 0.0),
            ("Max Steps", "steps", 500),
        ]

        for i, (label, key, default) in enumerate(param_names):
            row = i // 3
            col = (i % 3) * 2

            ttk.Label(input_frame, text=label).grid(row=row, column=col, sticky=tk.W, padx=5, pady=5)
            self.conv_params[key] = tk.StringVar(value=str(default))
            ttk.Entry(input_frame, textvariable=self.conv_params[key], width=15).grid(
                row=row, column=col+1, sticky=tk.W, padx=5, pady=5
            )

        # Option type
        row = 2
        col = 4
        ttk.Label(input_frame, text="Option Type").grid(row=row, column=col, sticky=tk.W, padx=5, pady=5)
        self.conv_option_type = tk.StringVar(value="call")
        ttk.Combobox(input_frame, textvariable=self.conv_option_type, values=["call", "put"],
                     width=12, state="readonly").grid(row=row, column=col+1, sticky=tk.W, padx=5, pady=5)

        ttk.Button(input_frame, text="Analyze Convergence",
                   command=self._analyze_convergence).grid(row=3, column=4, columnspan=2, pady=10, sticky=tk.W)

        # Canvas for convergence plot
        self.conv_canvas_frame = ttk.LabelFrame(self.convergence_frame, text="Convergence Plot")
        self.conv_canvas_frame.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

    def _get_params_dict(self, params_dict):
        """Convert string parameters to float."""
        try:
            result = {
                "spot": float(params_dict["spot"].get()),
                "strike": float(params_dict["strike"].get()),
                "maturity": float(params_dict["maturity"].get()),
                "risk_free_rate": float(params_dict["risk_free_rate"].get()),
                "volatility": float(params_dict["volatility"].get()),
                "dividend_yield": float(params_dict["dividend_yield"].get()),
                "steps": int(params_dict["steps"].get()),
            }
            if "num_paths" in params_dict:
                result["num_paths"] = int(params_dict["num_paths"].get())
            return result
        except ValueError as e:
            messagebox.showerror("Input Error", f"Invalid input: {str(e)}")
            return None

    def _price_for_model(
        self, model, option_type, exercise_style,
        spot, strike, maturity, risk_free_rate,
        volatility, dividend_yield, steps,
        num_paths=20_000, seed=None,
    ):
        """Price an option with the given model, unifying the five call signatures."""

        if model == "Black-Scholes":
            return black_scholes_price(
                spot=spot,
                strike=strike,
                maturity=maturity,
                risk_free_rate=risk_free_rate,
                volatility=volatility,
                dividend_yield=dividend_yield,
                option_type=option_type,
            )

        if model == "Binomial":
            return binomial_option_price(
                spot=spot,
                strike=strike,
                maturity=maturity,
                risk_free_rate=risk_free_rate,
                volatility=volatility,
                option_type=option_type,
                exercise_style=exercise_style,
                dividend_yield=dividend_yield,
                steps=steps,
            )

        if model == "Trinomial":
            return trinomial_option_price(
                spot=spot,
                strike=strike,
                maturity=maturity,
                risk_free_rate=risk_free_rate,
                volatility=volatility,
                option_type=option_type,
                exercise_style=exercise_style,
                dividend_yield=dividend_yield,
                steps=steps,
            )

        if model == "Monte Carlo":
            return monte_carlo_option_price(
                spot=spot,
                strike=strike,
                maturity=maturity,
                risk_free_rate=risk_free_rate,
                volatility=volatility,
                option_type=option_type,
                exercise_style=exercise_style,
                dividend_yield=dividend_yield,
                num_paths=num_paths,
                num_steps=steps,
                seed=seed,
            )

        if model == "PDE":
            return pde_option_price(
                spot=spot,
                strike=strike,
                maturity=maturity,
                risk_free_rate=risk_free_rate,
                volatility=volatility,
                option_type=option_type,
                exercise_style=exercise_style,
                dividend_yield=dividend_yield,
                space_steps=max(steps, 100),
                time_steps=steps,
            )

        raise ValueError(f"Unknown model: {model}")

    def _calculate_single_price(self):
        """Calculate option price for selected model."""
        params = self._get_params_dict(self.params)
        if params is None:
            return

        try:
            option_type = self.option_type.get()
            exercise_style = self.exercise_style.get()
            model = self.model.get()

            if model == "Black-Scholes" and exercise_style == "american":
                messagebox.showwarning("Warning",
                    "Black-Scholes only supports European options. Using European.")
                exercise_style = "european"

            price = self._price_for_model(
                model, option_type, exercise_style,
                params["spot"], params["strike"], params["maturity"],
                params["risk_free_rate"], params["volatility"],
                params["dividend_yield"], params["steps"],
                num_paths=params.get("num_paths", 20_000),
            )

            # Display results
            self.results_text.config(state=tk.NORMAL)
            self.results_text.delete(1.0, tk.END)

            results = f"""
OPTION PRICING RESULTS

Model: {model}
Option Type: {option_type.upper()}
Exercise Style: {exercise_style.upper()}

PARAMETERS:
  Spot Price:        {params['spot']:.4f}
  Strike Price:      {params['strike']:.4f}
  Maturity (years):  {params['maturity']:.4f}
  Risk-Free Rate:    {params['risk_free_rate']:.4f} ({params['risk_free_rate']*100:.2f}%)
  Volatility:        {params['volatility']:.4f} ({params['volatility']*100:.2f}%)
  Dividend Yield:    {params['dividend_yield']:.4f} ({params['dividend_yield']*100:.2f}%)
  Steps:             {params['steps']}
  MC Paths:          {params.get('num_paths', 20_000)}

RESULTS:
  Option Price:      {price:.6f}

            """

            self.results_text.insert(tk.END, results.strip())
            self.results_text.config(state=tk.DISABLED)

        except Exception as e:
            messagebox.showerror("Calculation Error", f"Error calculating price: {str(e)}")

    def _compute_greeks(
        self, model, option_type, exercise_style,
        spot, strike, maturity, risk_free_rate,
        volatility, dividend_yield, steps, num_paths=20_000,
    ):
        """
        Compute price and Greeks at a single point.

        Uses the closed-form Black-Scholes Greeks when the model is
        Black-Scholes (exact, no discretization noise). For the other
        models (Binomial, Trinomial, Monte Carlo, PDE), Greeks are
        obtained by central finite differences on the model's own
        price ("bump and reprice"), which also works for American
        exercise, where no closed form exists.

        For Monte Carlo, all bumped repricings share the same random
        seed (common random numbers): otherwise the sampling noise
        between two independent simulations would swamp the finite
        difference, especially for Gamma, which divides by h^2.

        Conventions match quant_research.pricing.vanilla.greeks:
        Vega / Rho are the price change per 1.00 absolute change in
        volatility / rate, and Theta is the price decay per calendar year.
        """

        if model == "Black-Scholes":
            price = black_scholes_price(
                spot=spot, strike=strike, maturity=maturity,
                risk_free_rate=risk_free_rate, volatility=volatility,
                dividend_yield=dividend_yield, option_type=option_type,
            )
            greeks = black_scholes_greeks(
                spot=spot, strike=strike, maturity=maturity,
                risk_free_rate=risk_free_rate, volatility=volatility,
                dividend_yield=dividend_yield, option_type=option_type,
            )
            return {"price": price, **greeks}

        mc_seed = 2024 if model == "Monte Carlo" else None

        def price_at(s=spot, sigma=volatility, r=risk_free_rate, t=maturity):
            return self._price_for_model(
                model, option_type, exercise_style,
                s, strike, t, r, sigma, dividend_yield, steps,
                num_paths=num_paths, seed=mc_seed,
            )

        # The spot bump must be wider than the model's own discretization
        # scale (~ spot * vol * sqrt(dt)), otherwise Gamma picks up tree /
        # simulation noise instead of the true curvature.
        dt = maturity / steps
        h_spot = max(spot * volatility * np.sqrt(dt) * 2.0, spot * 0.01, 1e-3)
        h_vol = max(volatility * 0.01, 1e-4)
        h_rate = 1e-4
        h_time = max(maturity * 0.01, 1e-4)

        price_0 = price_at()

        price_up_s = price_at(s=spot + h_spot)
        price_down_s = price_at(s=max(spot - h_spot, 1e-6))
        delta = (price_up_s - price_down_s) / (2 * h_spot)
        gamma = (price_up_s - 2 * price_0 + price_down_s) / (h_spot**2)

        price_up_vol = price_at(sigma=volatility + h_vol)
        price_down_vol = price_at(sigma=max(volatility - h_vol, 1e-6))
        vega = (price_up_vol - price_down_vol) / (2 * h_vol)

        price_up_rate = price_at(r=risk_free_rate + h_rate)
        price_down_rate = price_at(r=risk_free_rate - h_rate)
        rho = (price_up_rate - price_down_rate) / (2 * h_rate)

        t_up = maturity + h_time
        t_down = max(maturity - h_time, 1e-6)
        price_up_t = price_at(t=t_up)
        price_down_t = price_at(t=t_down)
        # Theta is the decay per calendar year, i.e. -dPrice/dMaturity.
        theta = -(price_up_t - price_down_t) / (t_up - t_down)

        return {
            "price": price_0,
            "delta": delta,
            "gamma": gamma,
            "vega": vega,
            "theta": theta,
            "rho": rho,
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

        option_type = self.option_type.get()
        exercise_style = self.exercise_style.get()
        model = self.model.get()

        if model == "Black-Scholes" and exercise_style == "american":
            exercise_style = "european"

        self.greeks_status_label.config(text="Computing...")
        self.root.config(cursor="watch")
        self.root.update()

        try:
            spot = params["spot"]
            strike = params["strike"]
            maturity = params["maturity"]
            risk_free_rate = params["risk_free_rate"]
            volatility = params["volatility"]
            dividend_yield = params["dividend_yield"]
            steps = params["steps"]
            num_paths = params.get("num_paths", 20_000)

            point_greeks = self._compute_greeks(
                model, option_type, exercise_style,
                spot, strike, maturity, risk_free_rate,
                volatility, dividend_yield, steps, num_paths,
            )

            # Numeric summary
            self.greeks_text.config(state=tk.NORMAL)
            self.greeks_text.delete(1.0, tk.END)
            summary = f"""Model: {model}  |  {option_type.upper()}  |  {exercise_style.upper()}

Price:  {point_greeks['price']:>12.6f}
Delta:  {point_greeks['delta']:>12.6f}
Gamma:  {point_greeks['gamma']:>12.6f}
Vega:   {point_greeks['vega']:>12.6f}
Theta:  {point_greeks['theta']:>12.6f}
Rho:    {point_greeks['rho']:>12.6f}
"""
            self.greeks_text.insert(tk.END, summary)
            self.greeks_text.config(state=tk.DISABLED)

            # Profiles across a spot range, for the plot tabs
            low = max(0.4 * min(spot, strike), 0.01)
            high = 1.8 * max(spot, strike)
            spot_grid = np.linspace(low, high, 31)

            if option_type == "call":
                payoff = np.maximum(spot_grid - strike, 0.0)
            else:
                payoff = np.maximum(strike - spot_grid, 0.0)

            price_profile = []
            delta_profile = []
            gamma_profile = []
            vega_profile = []
            theta_profile = []
            rho_profile = []

            for s in spot_grid:
                g = self._compute_greeks(
                    model, option_type, exercise_style,
                    float(s), strike, maturity, risk_free_rate,
                    volatility, dividend_yield, steps, num_paths,
                )
                price_profile.append(g["price"])
                delta_profile.append(g["delta"])
                gamma_profile.append(g["gamma"])
                vega_profile.append(g["vega"])
                theta_profile.append(g["theta"])
                rho_profile.append(g["rho"])

            self._plot_greek_profile(
                self.payoff_tab_frame, spot_grid,
                [
                    ("Payoff (intrinsic)", payoff, "--"),
                    ("Option price", price_profile, "-"),
                ],
                spot, "Payoff & Price vs Spot", "Value",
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

            self.greeks_status_label.config(text="")

        except Exception as e:
            self.greeks_status_label.config(text="")
            messagebox.showerror("Greeks Error", f"Error calculating Greeks: {str(e)}")
        finally:
            self.root.config(cursor="")

    def _compare_models(self):
        """Compare all three models."""
        params = self._get_params_dict(self.comp_params)
        if params is None:
            return

        try:
            option_type = self.comp_option_type.get()
            exercise_style = self.comp_exercise_style.get()
            num_paths = params.get("num_paths", 20_000)

            # Calculate prices for every model
            prices = [
                self._price_for_model(
                    model, option_type, exercise_style,
                    params["spot"], params["strike"], params["maturity"],
                    params["risk_free_rate"], params["volatility"],
                    params["dividend_yield"], params["steps"],
                    num_paths=num_paths,
                )
                for model in PRICING_MODELS
            ]
            models = PRICING_MODELS

            # Create comparison plot
            colors = ["tab:blue", "tab:green", "tab:red", "tab:orange", "tab:purple"]

            fig = Figure(figsize=(10, 6), dpi=100, layout="constrained")
            ax = fig.add_subplot(111)

            bars = ax.bar(models, prices, color=colors, alpha=0.7, edgecolor="black", linewidth=2)

            # Add value labels on bars
            for bar, price in zip(bars, prices):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{price:.4f}',
                       ha='center', va='bottom', fontsize=11, fontweight='bold')

            ax.set_ylabel("Option Price", fontsize=12, fontweight='bold')
            ax.set_title(f"{option_type.upper()} Option Price Comparison ({exercise_style.upper()})\n" +
                        f"Spot={params['spot']:.2f}, Strike={params['strike']:.2f}, " +
                        f"Vol={params['volatility']*100:.1f}%", fontsize=12, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
            ax.margins(y=0.12)

            # Clear previous canvas
            for widget in self.canvas_frame.winfo_children():
                widget.destroy()

            canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

            # Add statistics: every model vs the Black-Scholes reference
            bs_price = prices[0]
            avg_price = np.mean(prices)
            max_diff = max(prices) - min(prices)

            diff_lines = "\n".join(
                f"  {model} vs Black-Scholes: {abs(price - bs_price):.6f}"
                for model, price in zip(models[1:], prices[1:])
            )

            stats_text = f"""
Comparison Statistics:
  Average Price: {avg_price:.6f}
  Max Difference: {max_diff:.6f}
{diff_lines}
            """

            stats_label = ttk.Label(self.canvas_frame, text=stats_text, justify=tk.LEFT)
            stats_label.pack(side=tk.BOTTOM, pady=5, before=canvas.get_tk_widget())

        except Exception as e:
            messagebox.showerror("Comparison Error", f"Error comparing models: {str(e)}")

    def _analyze_convergence(self):
        """Analyze convergence of tree models to BS price."""
        params = self._get_params_dict(self.conv_params)
        if params is None:
            return

        try:
            option_type = self.conv_option_type.get()
            max_steps = params["steps"]

            # BS price (reference)
            bs_price = black_scholes_price(
                spot=params["spot"],
                strike=params["strike"],
                maturity=params["maturity"],
                risk_free_rate=params["risk_free_rate"],
                volatility=params["volatility"],
                dividend_yield=params["dividend_yield"],
                option_type=option_type,
            )

            # Convergence analysis
            steps_range = np.linspace(10, max_steps, 50, dtype=int)
            binomial_prices = []
            trinomial_prices = []
            pde_prices = []
            binomial_errors = []
            trinomial_errors = []
            pde_errors = []

            for steps in steps_range:
                bin_price = binomial_option_price(
                    spot=params["spot"],
                    strike=params["strike"],
                    maturity=params["maturity"],
                    risk_free_rate=params["risk_free_rate"],
                    volatility=params["volatility"],
                    option_type=option_type,
                    exercise_style="european",
                    dividend_yield=params["dividend_yield"],
                    steps=steps,
                )

                tri_price = trinomial_option_price(
                    spot=params["spot"],
                    strike=params["strike"],
                    maturity=params["maturity"],
                    risk_free_rate=params["risk_free_rate"],
                    volatility=params["volatility"],
                    option_type=option_type,
                    exercise_style="european",
                    dividend_yield=params["dividend_yield"],
                    steps=steps,
                )

                pde_price = pde_option_price(
                    spot=params["spot"],
                    strike=params["strike"],
                    maturity=params["maturity"],
                    risk_free_rate=params["risk_free_rate"],
                    volatility=params["volatility"],
                    option_type=option_type,
                    exercise_style="european",
                    dividend_yield=params["dividend_yield"],
                    space_steps=max(int(steps), 2),
                    time_steps=max(int(steps), 2),
                )

                binomial_prices.append(bin_price)
                trinomial_prices.append(tri_price)
                pde_prices.append(pde_price)
                binomial_errors.append(abs(bin_price - bs_price))
                trinomial_errors.append(abs(tri_price - bs_price))
                pde_errors.append(abs(pde_price - bs_price))

            # Create convergence plot
            fig = Figure(figsize=(12, 6), dpi=100, layout="constrained")

            # Price convergence
            ax1 = fig.add_subplot(121)
            ax1.plot(steps_range, binomial_prices, 'o-', label='Binomial', linewidth=2, markersize=5)
            ax1.plot(steps_range, trinomial_prices, 's-', label='Trinomial', linewidth=2, markersize=5)
            ax1.plot(steps_range, pde_prices, '^-', label='PDE', linewidth=2, markersize=5)
            ax1.axhline(y=bs_price, color='r', linestyle='--', label='Black-Scholes', linewidth=2)
            ax1.set_xlabel('Number of Steps', fontsize=11, fontweight='bold')
            ax1.set_ylabel('Option Price', fontsize=11, fontweight='bold')
            ax1.set_title('Price Convergence', fontsize=12, fontweight='bold')
            ax1.legend(fontsize=10)
            ax1.grid(True, alpha=0.3)

            # Error convergence (log scale)
            ax2 = fig.add_subplot(122)
            ax2.semilogy(steps_range, binomial_errors, 'o-', label='Binomial Error', linewidth=2, markersize=5)
            ax2.semilogy(steps_range, trinomial_errors, 's-', label='Trinomial Error', linewidth=2, markersize=5)
            ax2.semilogy(steps_range, pde_errors, '^-', label='PDE Error', linewidth=2, markersize=5)
            ax2.set_xlabel('Number of Steps', fontsize=11, fontweight='bold')
            ax2.set_ylabel('Absolute Error (log scale)', fontsize=11, fontweight='bold')
            ax2.set_title('Error Convergence', fontsize=12, fontweight='bold')
            ax2.legend(fontsize=10)
            ax2.grid(True, alpha=0.3, which='both')


            # Clear previous canvas
            for widget in self.conv_canvas_frame.winfo_children():
                widget.destroy()

            canvas = FigureCanvasTkAgg(fig, master=self.conv_canvas_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        except Exception as e:
            messagebox.showerror("Convergence Error", f"Error analyzing convergence: {str(e)}")


if __name__ == "__main__":
    root = tk.Tk()
    app = OptionPricingGUI(root)
    root.mainloop()
