"""Pricing and risk GUI for barriers, digitals, reverse convertibles, autocallables and worst-of."""

from __future__ import annotations

import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from quant_research.data.loaders.stock_market import (
    US_LARGE_CAPS,
    basket_assets,
    historical_correlation,
    load_closes,
    load_stock,
)
from quant_research.gui.help_bubbles import HelpBubbles
from quant_research.pricing.autocallable_models import (
    athena,
    fair_coupon,
    note_mc,
    note_pde,
    phoenix,
    reverse_convertible,
)
from quant_research.pricing.barrier_models import (
    BARRIER_TYPES,
    LocalVolSurface,
    barrier_bs_price,
    barrier_greeks,
    barrier_mc_price,
    is_knocked,
)
from quant_research.pricing.basket_models import (
    BASKETS,
    basket_fair_coupon,
    basket_note,
    basket_option,
    basket_option_bs,
    basket_sensitivities,
    correlation_matrix,
)
from quant_research.pricing.digital_models import (
    PAYOFF_TYPES,
    digital_greeks,
    digital_price,
    digital_skew_price,
    digital_spread_price,
)
from quant_research.pricing.vanilla.black_scholes import black_scholes_price
from quant_research.pricing.vanilla.greeks import black_scholes_greeks

# Display name -> (engine model name, available methods, default first).
MODELS = {
    "Black-Scholes": ("black-scholes", ("Closed form", "PDE", "Monte Carlo")),
    "Local volatility (skew)": ("local-vol", ("PDE", "Monte Carlo")),
    "Heston": ("heston", ("Monte Carlo",)),
    "Merton jumps": ("merton", ("Monte Carlo",)),
}
METHODS = {"Closed form": "analytic", "PDE": "pde", "Monte Carlo": "mc"}

# Greek -> (display factor, unit). Engines return per-unit, per-year numbers.
UNITS = {
    "price": (1.0, ""),
    "delta": (1.0, "per 1 of spot"),
    "gamma": (1.0, "delta per 1 of spot"),
    "vega": (0.01, "per vol point"),
    "theta": (1.0 / 365.0, "per calendar day"),
    "rho": (0.01, "per 1% of rate"),
}

# Notes: value in % of the notional, spot in % of the initial level.
NOTE_UNITS = {
    "price": (100.0, "% of notional"),
    "delta": (1.0, "per 1% of spot"),
    "gamma": (0.01, "delta per 1% of spot"),
    "vega": (1.0, "per vol point"),
    "theta": (100.0 / 365.0, "per calendar day"),
    "rho": (1.0, "per 1% of rate"),
    "credit": (1.0, "per 1% of issuer spread"),
}
NOTE_PRODUCTS = ("Reverse convertible", "Athena (autocall)", "Phoenix (autocall)")
MANUAL = "Manual inputs"
STOCKS = {MANUAL: None, **{f"{name} ({ticker})": ticker for ticker, name in US_LARGE_CAPS.items()}}
NO_STOCK = "None"
BASKET_OPTIONS = {"Call option": "call", "Put option": "put"}
CORRELATIONS = ("1-year history", "Manual")
PROTECTIONS = {"At maturity only": "maturity", "Continuous": "continuous"}

MARKET_FIELDS = [
    ("Spot", "spot", "100"),
    ("Strike K", "strike", "100"),
    ("Maturity (years)", "maturity", "1"),
    ("Risk-free rate", "risk_free_rate", "0.04"),
    ("Dividend yield", "dividend_yield", "0.01"),
    ("Volatility (ATM)", "volatility", "0.20"),
]

NOTES = """BARRIER OPTIONS

In: the vanilla exists only if the barrier is touched. Out: it disappears at the first touch. No rebate, continuous monitoring. In + Out = vanilla.
If the spot is already beyond the barrier, the barrier is considered touched: Out = 0, In = vanilla.

Closed form: Reiner-Rubinstein (Black-Scholes).
PDE: Crank-Nicolson on log-spot, with a node exactly on the barrier.
Monte Carlo: Brownian bridge between two dates, so that touches between simulation dates are counted. Exact for Black-Scholes, approximate for the other models (variance frozen over one step).

Local volatility: Dupire volatility of a parametric skew, sigma(K) = ATM + skew * ln(K/F) near the money. Heston and Merton parameters are illustrative. Nothing here is calibrated to market quotes.

DIGITAL OPTIONS

Cash-or-nothing pays a fixed amount, asset-or-nothing pays S_T, if the option finishes in the money.
A cash digital is the limit of a narrow call (or put) spread. Delta and gamma explode near the strike close to maturity: compare the curves at several maturities.
With a skew, the digital is not worth Q exp(-rT) N(d2): a term vega(vanilla) times the slope of the smile appears. A negative skew raises the digital call and lowers the digital put.
The "conservative" spread over-replicates the payoff: it is the price a seller would book.

REVERSE CONVERTIBLES & AUTOCALLABLES

All levels are in % of the initial fixing, prices in % of the notional, coupons per year. One underlying; see the last section for worst-of.
Reverse convertible: guaranteed coupons, the investor sells a put to the issuer. Barrier = 100% gives the plain version.
Athena: coupons accumulate and are paid only when the note is called. Phoenix: coupons are paid during the life if the underlying is above the coupon barrier; with memory, missed coupons are caught up.
At maturity, if never called: 100%, or S_T / S_0 if the protection barrier is breached.
Price and Greeks: finite differences. Call and loss probabilities: Monte Carlo on the same model. These probabilities are risk-neutral, not forecasts.
Issuer spread: every flow is discounted at rate + spread, because the note is a debt of the issuer. Fair coupon: the coupon that makes the note worth 100% minus the seller's margin.
Underlying: pick one of ten large US stocks to price on Yahoo option quotes. The whole volatility surface (SSVI) is calibrated and turned into a local volatility; the dividend yield comes from the forward implied by put-call parity; the rate is the 13-week T-bill. Beyond the longest listed option (about two years) the volatility is extrapolated. Quotes are only reliable while the US market is open (15:30-22:00 Paris time): otherwise the last good snapshot is used.
The issuer spread is not a market input: enter it yourself. On a calibrated surface, vega moves the one-year volatility by one point and the other maturities in proportion.
With a skew, the local volatility model is used. It is known to flatten the future smile, which matters for autocallables: the price is a reference, not a quote.

WORST-OF & BEST-OF

Two or three stocks, each with its own calibrated local volatility, and correlated Brownian motions. Every stock is measured from its own initial fixing; the product only looks at the worst (or the best) of them.
Price: Monte Carlo. The Black-Scholes closed form (Stulz / Johnson, at-the-money volatilities, no skew) is shown for options as an order of magnitude.
Correlation: Yahoo gives no implied correlation, so the default is the correlation of daily returns over one year. It is an assumption, not a market price, and usually rises in a crash. Change it by hand to see its effect.
The buyer of a worst-of note is long correlation: the more the stocks move together, the less bad the worst one is. A low correlation gives a higher coupon because the risk is higher.
Delta and vega are per stock; the correlation sensitivity moves every pair by one point. A best-of barrier can only be observed at maturity.

GREEKS

Vega is per volatility point, theta per calendar day, rho per 1% of rate.
Barrier Greeks are computed by bump-and-reprice. Near the barrier the bump is one-sided, so it never mixes the live option and the knocked one. Delta really jumps at the barrier: the gap in the curves is not a numerical error.
Vega moves the whole volatility level (Heston: initial and long-run volatility together). Monte Carlo gamma remains noisy: prefer the closed form or the PDE when available.
"""


class _ProductTab(ttk.Frame):
    """Inputs on the left, results and charts on the right."""

    units = UNITS
    first_chart, second_chart = "Price & Greeks vs spot", "Payoff at maturity"

    def __init__(self, parent):
        super().__init__(parent)
        self.vars = {}
        self._executor = ThreadPoolExecutor(max_workers=1)
        self.inputs = ttk.Frame(self)
        self.inputs.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 5), pady=4)
        right = ttk.Frame(self)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(5, 10), pady=10)
        self.result_text = tk.Text(right, height=13, wrap=tk.WORD, state=tk.DISABLED, font=("Menlo", 12))
        self.result_text.pack(fill=tk.X)
        self.charts = ttk.Notebook(right)
        self.charts.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        self.greeks_figure, self.greeks_canvas = self._chart(self.first_chart)
        self.payoff_figure, self.payoff_canvas = self._chart(self.second_chart)

    def _chart(self, title):
        frame = ttk.Frame(self.charts)
        self.charts.add(frame, text=title)
        figure = Figure(figsize=(9, 5.5), dpi=100, layout="constrained")
        canvas = FigureCanvasTkAgg(figure, master=frame)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        return figure, canvas

    def _group(self, title, fields):
        box = ttk.LabelFrame(self.inputs, text=title)
        box.pack(fill=tk.X, pady=(0, 2))
        for row, (label, key, default) in enumerate(fields):
            self.vars[key] = tk.StringVar(value=default)
            ttk.Label(box, text=label).grid(row=row, column=0, sticky=tk.W, padx=6, pady=1)
            ttk.Entry(box, textvariable=self.vars[key], width=10).grid(row=row, column=1, sticky=tk.E, padx=6, pady=1)
        box.columnconfigure(0, weight=1)
        return box

    def _choices(self, title, fields):
        box = ttk.LabelFrame(self.inputs, text=title)
        box.pack(fill=tk.X, pady=(0, 2))
        boxes = {}
        for row, (label, key, values) in enumerate(fields):
            self.vars[key] = tk.StringVar(value=values[0])
            ttk.Label(box, text=label).grid(row=row, column=0, sticky=tk.W, padx=6, pady=1)
            boxes[key] = ttk.Combobox(box, textvariable=self.vars[key], values=values, state="readonly", width=20)
            boxes[key].grid(row=row, column=1, sticky=tk.E, padx=6, pady=1)
        box.columnconfigure(0, weight=1)
        return boxes

    def _action(self):
        self.button = ttk.Button(self.inputs, text="Calculate", command=self.calculate)
        self.button.pack(fill=tk.X, pady=2)
        footer = ttk.Frame(self.inputs)
        footer.pack(fill=tk.X)
        self.status = ttk.Label(footer, text="")
        self.status.pack(side=tk.LEFT)

    def _numbers(self, *keys):
        values = {}
        for key in keys:
            try:
                values[key] = float(self.vars[key].get().replace(",", "."))
            except ValueError:
                raise ValueError(f"{key.replace('_', ' ')} is not a number.") from None
        return values

    # Subclasses implement read() -> inputs, compute(inputs) -> results (worker
    # thread, no Tk access) and show(inputs, results).
    def calculate(self):
        try:
            inputs = self.read()
        except ValueError as exc:
            messagebox.showerror("Invalid input", str(exc))
            return
        self.button.config(state=tk.DISABLED)
        self.status.config(text="Calculating…")
        self._poll(inputs, self._executor.submit(self.compute, inputs))

    def _poll(self, inputs, future):
        if not future.done():
            self.after(50, self._poll, inputs, future)
            return
        self.button.config(state=tk.NORMAL)
        self.status.config(text="")
        try:
            self.show(inputs, future.result())
        except Exception as exc:
            messagebox.showerror("Pricing error", str(exc))

    def _write(self, content):
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, content)
        self.result_text.config(state=tk.DISABLED)

    def _greeks_lines(self, greeks):
        return "\n".join(f"{name.capitalize():<7}{greeks[name] * factor:>12.6f}  {unit}"
                         for name, (factor, unit) in self.units.items() if name != "price")

    def _plot_greeks(self, curves, verticals):
        """``curves`` is a list of (label, style dict, spots, greeks dict)."""
        self.greeks_figure.clear()
        axes = self.greeks_figure.subplots(2, 3)
        for ax, (name, (factor, unit)) in zip(axes.flat, self.units.items()):
            for label, style, spots, greeks in curves:
                ax.plot(spots, np.asarray(greeks[name]) * factor, label=label, **style)
            for x, color, dash in verticals:
                ax.axvline(x, color=color, linestyle=dash, linewidth=1)
            ax.set_title(name.capitalize() + (f" ({unit})" if unit else ""), fontsize=10)
            ax.tick_params(labelsize=8)
            ax.grid(alpha=0.3)
        for ax in axes[1]:
            ax.set_xlabel("Spot", fontsize=9)
        axes[0, 0].legend(fontsize=8)
        self.greeks_canvas.draw_idle()


class BarrierTab(_ProductTab):
    def __init__(self, parent):
        super().__init__(parent)
        self._choices("Contract", [
            ("Barrier type", "barrier_type", BARRIER_TYPES),
            ("Option", "option_type", ("put", "call")),
        ])
        self._group("Market & contract", MARKET_FIELDS[:2] + [("Barrier H", "barrier", "80")] + MARKET_FIELDS[2:])
        boxes = self._choices("Model", [
            ("Volatility model", "model", tuple(MODELS)),
            ("Method", "method", MODELS["Black-Scholes"][1]),
        ])
        self.method_box = boxes["method"]
        boxes["model"].bind("<<ComboboxSelected>>", lambda _event: self._model_changed())
        self.option_groups = {
            "local-vol": self._group("Local volatility", [("Skew (dσ/dlnK)", "skew", "-0.15")]),
            "heston": self._group("Heston", [
                ("Mean reversion κ", "mean_reversion", "2.0"), ("Long-run volatility", "long_run_volatility", "0.20"),
                ("Vol of vol", "vol_of_vol", "0.40"), ("Spot/vol correlation", "correlation", "-0.70")]),
            "merton": self._group("Merton jumps", [
                ("Jumps per year", "jump_intensity", "0.5"), ("Mean log-jump", "jump_mean", "-0.08"),
                ("Jump volatility", "jump_volatility", "0.12")]),
            "mc": self._group("Monte Carlo", [("Paths", "n_paths", "20000"), ("Time steps", "n_steps", "50")]),
        }
        self._action()
        self.vars["method"].trace_add("write", lambda *_: self._refresh_groups())
        self._refresh_groups()

    def _model_changed(self):
        methods = MODELS[self.vars["model"].get()][1]
        self.method_box.config(values=methods)
        self.vars["method"].set(methods[0])

    def _refresh_groups(self):
        """Only show the parameters used by the selected model and method."""
        visible = {MODELS[self.vars["model"].get()][0], METHODS[self.vars["method"].get()]}
        for name, box in self.option_groups.items():
            box.pack_forget()
            if name in visible:
                options = {"before": self.button} if hasattr(self, "button") else {}
                box.pack(fill=tk.X, pady=(0, 2), **options)

    def read(self):
        contract = self._numbers("spot", "strike", "barrier", "maturity", "risk_free_rate",
                                 "dividend_yield", "volatility")
        contract.update(barrier_type=self.vars["barrier_type"].get(), option_type=self.vars["option_type"].get())
        barrier_bs_price(**contract)  # validates before starting the worker
        model = MODELS[self.vars["model"].get()][0]
        method = METHODS[self.vars["method"].get()]
        engine = {}
        if model == "local-vol":
            engine["local_vol_surface"] = LocalVolSurface(
                contract["spot"], contract["risk_free_rate"], contract["dividend_yield"],
                contract["volatility"], self._numbers("skew")["skew"])
        elif model == "heston":
            engine.update(self._numbers("mean_reversion", "long_run_volatility", "vol_of_vol", "correlation"))
        elif model == "merton":
            engine.update(self._numbers("jump_intensity", "jump_mean", "jump_volatility"))
        if method == "mc":
            sizes = {key: int(value) for key, value in self._numbers("n_paths", "n_steps").items()}
            if sizes["n_paths"] < 1000 or sizes["n_steps"] < 5:
                raise ValueError("Use at least 1,000 paths and 5 time steps.")
            engine.update(sizes, model=model)
        return {"contract": contract, "method": method, "engine": engine,
                "label": f"{self.vars['model'].get()} / {self.vars['method'].get()}"}

    def compute(self, inputs):
        contract, engine, method = inputs["contract"], inputs["engine"], inputs["method"]
        spot, barrier = contract["spot"], contract["barrier"]
        results = {"point": barrier_greeks(**contract, method=method, **engine),
                   "closed_form": barrier_bs_price(**contract)}
        if method == "mc":
            results["mc"] = barrier_mc_price(**contract, **engine)

        count = 161 if method != "mc" else 13 if "local_vol_surface" in engine else 25
        low, high = min(0.65 * spot, 0.9 * barrier), max(1.35 * spot, 1.1 * barrier)
        # Two points glued to H plus a NaN at H draw the jump as a real gap.
        near = barrier * np.array([1 - 1e-6, 1.0, 1 + 1e-6])
        grid = np.unique(np.concatenate([np.linspace(low, high, count), near]))
        profile = barrier_greeks(**{**contract, "spot": grid}, method=method, **engine)
        at_barrier = grid == near[1]
        for values in profile.values():
            values[at_barrier] = np.nan
        market = {k: contract[k] for k in ("strike", "maturity", "risk_free_rate", "volatility",
                                           "dividend_yield", "option_type")}
        rows = [{"price": black_scholes_price(spot=float(s), **market),
                 **black_scholes_greeks(spot=float(s), **market)} for s in grid]
        results.update(grid=grid, profile=profile,
                       vanilla={name: np.array([row[name] for row in rows]) for name in UNITS})
        return results

    def show(self, inputs, results):
        c = inputs["contract"]
        kind = f"{c['barrier_type']} {c['option_type']}"
        vanilla = black_scholes_price(**{k: c[k] for k in c if k not in ("barrier", "barrier_type")})
        lines = [f"{kind.upper()}   K={c['strike']:g}  H={c['barrier']:g}  T={c['maturity']:g}y", inputs["label"], ""]
        if is_knocked(c["spot"], c["barrier"], c["barrier_type"]):
            state = "worth 0" if c["barrier_type"].endswith("out") else "a plain vanilla"
            lines.append(f"Warning: the spot is already beyond the barrier, the option is {state}.")
        price_line = f"Price  {results['point']['price']:>12.6f}"
        if "mc" in results:
            price_line += (f"  ± {1.96 * results['mc']['standard_error']:.4f} (95%)"
                           f"   P(touch) = {results['mc']['touch_probability']:.1%}")
        lines += [price_line, self._greeks_lines(results["point"]), "",
                  f"Reference, flat Black-Scholes: barrier {results['closed_form']:.6f} | vanilla {vanilla:.6f}"]
        self._write("\n".join(lines))

        verticals = [(c["barrier"], "tab:red", "--"), (c["strike"], "gray", ":"), (c["spot"], "black", "-.")]
        self._plot_greeks([
            (kind, dict(color="tab:blue", linewidth=2), results["grid"], results["profile"]),
            ("vanilla (BS)", dict(color="tab:orange", linestyle="--", linewidth=1), results["grid"], results["vanilla"]),
        ], verticals)

        self.payoff_figure.clear()
        ax = self.payoff_figure.add_subplot(111)
        terminal = np.unique(np.append(np.linspace(0.5 * c["strike"], 1.5 * c["strike"], 401), c["barrier"]))
        sign = 1 if c["option_type"] == "call" else -1
        payoff = np.maximum(sign * (terminal - c["strike"]), 0.0)
        knock_in = c["barrier_type"].endswith("in")
        ax.plot(terminal, payoff if knock_in else 0 * payoff, color="tab:red", linewidth=2, label="Barrier touched during life")
        # Finishing beyond H without touching it is impossible.
        possible = ~is_knocked(terminal, c["barrier"], c["barrier_type"])
        untouched = np.where(possible, 0.0 if knock_in else payoff, np.nan)
        ax.plot(terminal, untouched, color="tab:blue", linewidth=2, label="Barrier never touched")
        for x, color, dash, label in ((c["barrier"], "tab:red", "--", "Barrier H"), (c["strike"], "gray", ":", "Strike K")):
            ax.axvline(x, color=color, linestyle=dash, linewidth=1, label=label)
        ax.set(xlabel="Terminal spot S_T", ylabel="Payoff", title=f"{kind}: the payoff depends on the path")
        ax.grid(alpha=0.3)
        ax.legend()
        self.payoff_canvas.draw_idle()


class DigitalTab(_ProductTab):
    def __init__(self, parent):
        super().__init__(parent)
        self._choices("Contract", [
            ("Payoff", "payoff_type", PAYOFF_TYPES),
            ("Option", "option_type", ("call", "put")),
        ])
        self._group("Market & contract", MARKET_FIELDS + [("Cash payout Q", "payout", "10")])
        self._group("Spread replication (cash only)", [
            ("Spread width", "width", "2"), ("Skew (dσ/dlnK)", "skew", "-0.15")])
        self._action()

    def read(self):
        contract = self._numbers("spot", "strike", "maturity", "risk_free_rate",
                                 "dividend_yield", "volatility", "payout")
        contract.update(option_type=self.vars["option_type"].get(), payoff_type=self.vars["payoff_type"].get())
        if contract["payout"] <= 0:
            raise ValueError("The cash payout must be positive.")
        digital_price(**contract)
        return {"contract": contract, **self._numbers("width", "skew")}

    def compute(self, inputs):
        c = inputs["contract"]
        results = {"point": digital_greeks(**c)}
        cash = {k: v for k, v in c.items() if k != "payoff_type"}
        results["probability"] = digital_price(**{**cash, "payout": 1.0}) * np.exp(c["risk_free_rate"] * c["maturity"])
        if c["payoff_type"] == "cash-or-nothing":
            width, skew = inputs["width"], inputs["skew"]
            results["skewed"] = digital_skew_price(**cash, skew=skew)
            results["spread"] = digital_spread_price(**cash, width=width, skew=skew)
            results["conservative"] = digital_spread_price(**cash, width=width, skew=skew, placement="conservative")
        results["grid"] = np.linspace(0.65 * c["strike"], 1.35 * c["strike"], 401)
        results["profiles"] = [
            (t, digital_greeks(**{**c, "spot": results["grid"], "maturity": t}))
            for t in (c["maturity"], c["maturity"] / 4, c["maturity"] / 20)]
        return results

    def show(self, inputs, results):
        c = inputs["contract"]
        kind = f"{c['payoff_type']} {c['option_type']}"
        lines = [f"{kind.upper()}   K={c['strike']:g}  T={c['maturity']:g}y", "Black-Scholes closed form", "",
                 f"Price  {results['point']['price']:>12.6f}   risk-neutral P(in the money) = {results['probability']:.1%}",
                 self._greeks_lines(results["point"])]
        if "spread" in results:
            lines += ["", f"With skew: exact {results['skewed']:.6f} | {inputs['width']:g}-wide spread: "
                          f"centered {results['spread']:.6f}, conservative {results['conservative']:.6f}"]
        self._write("\n".join(lines))

        colors = ("tab:blue", "tab:orange", "tab:red")
        self._plot_greeks(
            [(f"T = {t:.3g}y", dict(color=color, linewidth=1.8), results["grid"], greeks)
             for color, (t, greeks) in zip(colors, results["profiles"])],
            [(c["strike"], "gray", ":"), (c["spot"], "black", "-.")])

        self.payoff_figure.clear()
        ax = self.payoff_figure.add_subplot(111)
        k, sign = c["strike"], 1 if c["option_type"] == "call" else -1
        terminal = np.linspace(0.8 * k, 1.2 * k, 2001)
        amount = c["payout"] if c["payoff_type"] == "cash-or-nothing" else terminal
        ax.plot(terminal, np.where(sign * (terminal - k) > 0, amount, 0.0), linewidth=2, label=kind)
        if "spread" in results:
            width = inputs["width"]
            for shift, label in ((0.5, "centered spread"), (1.0, "conservative spread")):
                # The long leg starts paying `shift * width` before the strike.
                ramp = np.clip((sign * (terminal - k) + shift * width) / width, 0.0, 1.0) * c["payout"]
                ax.plot(terminal, ramp, "--", linewidth=1.3, label=label)
        ax.axvline(k, color="gray", linestyle=":", linewidth=1, label="Strike K")
        ax.set(xlabel="Terminal spot S_T", ylabel="Payoff", title=f"{kind}: payoff and replication")
        ax.grid(alpha=0.3)
        ax.legend()
        self.payoff_canvas.draw_idle()


class _NoteInputs(_ProductTab):
    """Term sheet inputs and charts shared by the one-stock and basket tabs."""

    def _autocall_groups(self):
        self.autocall_group = self._group("Autocall", [
            ("Autocall trigger", "trigger", "100"), ("Step-down per year", "step_down", "0"),
            ("First call (years)", "first_call", "1")])
        self.phoenix_group = self._group("Phoenix coupon", [("Coupon barrier", "coupon_barrier", "70")])
        self.memory = tk.BooleanVar(value=True)
        ttk.Checkbutton(self.phoenix_group, text="Memory", variable=self.memory).grid(
            row=1, column=0, sticky=tk.W, padx=6, pady=1)

    def _read_note(self, product):
        terms = self._numbers("maturity", "frequency", "coupon", "barrier")
        if terms["frequency"] < 1 or terms["frequency"] != int(terms["frequency"]):
            raise ValueError("Observations per year must be a whole number, 1 or more.")
        if terms["maturity"] * terms["frequency"] > 60:
            raise ValueError("Use at most 60 observation dates.")
        kwargs = dict(maturity=terms["maturity"], coupon=terms["coupon"] / 100, barrier=terms["barrier"] / 100,
                      monitoring=PROTECTIONS[self.vars["monitoring"].get()], frequency=int(terms["frequency"]))
        if product == NOTE_PRODUCTS[0]:
            note = reverse_convertible(**kwargs)
        else:
            call = self._numbers("trigger", "step_down", "first_call")
            kwargs.update(trigger=call["trigger"] / 100, step_down=call["step_down"] / 100,
                          first_call=call["first_call"])
            if product == NOTE_PRODUCTS[1]:
                note = athena(**kwargs)
            else:
                note = phoenix(**kwargs, memory=self.memory.get(),
                               coupon_barrier=self._numbers("coupon_barrier")["coupon_barrier"] / 100)
        return note, kwargs["frequency"]

    def _draw_note_payoff(self, note, underlying="Underlying"):
        self.payoff_figure.clear()
        ax = self.payoff_figure.add_subplot(111)
        final = np.linspace(0.2, 1.5, 1301)
        coupon = note.coupon * (final >= note.coupon_barriers[-1])
        performance = np.minimum(final / note.strike, 1.0)
        called = final >= note.autocall_triggers[-1]
        kept = np.where(called | (final >= note.protection_barrier), 1.0, performance) + coupon
        if note.monitoring == "continuous":
            ax.plot(100 * final, 100 * (np.where(called, 1.0, performance) + coupon), color="tab:red", linewidth=2,
                    label="Barrier touched during life")
            kept = np.where(final > note.protection_barrier, kept, np.nan)
        ax.plot(100 * final, 100 * kept, color="tab:blue", linewidth=2,
                label="Barrier never touched" if note.monitoring == "continuous" else "Note")
        ax.plot(100 * final, 100 * final, color="gray", linestyle=":", label=underlying)
        ax.axvline(100 * note.protection_barrier, color="tab:red", linestyle="--", linewidth=1, label="Protection barrier")
        ax.set(xlabel="Final level (% of initial)", ylabel="Paid at maturity (% of notional)",
               title="If never called before maturity; catch-up of missed coupons not shown")
        ax.grid(alpha=0.3)
        ax.legend()
        self.payoff_canvas.draw_idle()

    def _draw_outcome(self, note, mc):
        never_called = 1 - mc["call_probability"].sum()
        self.outcome_figure.clear()
        left, right = self.outcome_figure.subplots(1, 2)
        dates = [f"{t:g}" for t in note.times]
        left.bar(dates, 100 * mc["call_probability"], color="tab:green", label="Called at this date")
        left.bar(["no call,\n100%", "no call,\nloss"] if len(dates) <= 8 else ["no call, 100%", "no call, loss"], [100 * (never_called - mc["loss_probability"]), 100 * mc["loss_probability"]],
                 color=["tab:blue", "tab:red"])
        left.set(xlabel="Observation date (years)", ylabel="Probability (%)", title="How the note ends")
        left.tick_params(axis="x", labelsize=8, rotation=90 if len(dates) > 8 else 0)
        received = 100 * mc["total_received"]
        right.hist(received, bins=50, weights=np.full(received.size, 100 / received.size), color="tab:blue")
        right.axvline(100, color="black", linestyle=":", linewidth=1)
        right.set(xlabel="Total received (% of notional, undiscounted)", ylabel="Probability (%)", title="What the investor receives")
        for ax in (left, right):
            ax.grid(alpha=0.3)
        self.outcome_canvas.draw_idle()


class NoteTab(_NoteInputs):
    """Reverse convertible, Athena and Phoenix on a single underlying."""

    units = NOTE_UNITS

    def __init__(self, parent):
        super().__init__(parent)
        self.result_text.config(height=15)
        self.outcome_figure, self.outcome_canvas = self._chart("Scenarios (risk-neutral)")
        self._stocks = {}  # ticker -> StockMarket, filled by the worker thread
        stock = self._choices("Underlying", [("Stock", "stock", tuple(STOCKS))])["stock"]
        stock.bind("<<ComboboxSelected>>", lambda _event: self._stock_changed())
        self._refresh = False
        boxes = self._choices("Contract", [
            ("Product", "product", NOTE_PRODUCTS),
            ("Barrier observed", "monitoring", tuple(PROTECTIONS)),
        ])
        boxes["product"].bind("<<ComboboxSelected>>", lambda _event: self._refresh_groups())
        self.terms_group = self._group("Terms (levels in % of initial)", [
            ("Maturity (years)", "maturity", "5"), ("Observations per year", "frequency", "1"),
            ("Coupon (% per year)", "coupon", "8"), ("Protection barrier", "barrier", "60")])
        self._autocall_groups()
        market = self._group("Market", [
            ("Spot (% of initial)", "spot", "100"), ("Volatility (ATM)", "volatility", "0.22"),
            ("Skew (dσ/dlnK), 0 = flat", "skew", "-0.15"), ("Risk-free rate", "risk_free_rate", "0.03"),
            ("Dividend yield", "dividend_yield", "0.02"), ("Issuer spread", "issuer_spread", "0.01"),
            ("Seller margin (%)", "margin", "2")])
        # These four come from the option quotes when a stock is selected.
        entries = [w for w in market.winfo_children() if isinstance(w, ttk.Entry)]
        self.quoted_entries = dict(zip(("volatility", "skew", "risk_free_rate", "dividend_yield"), entries[1:5]))
        self._manual_values = {}
        self._action()
        self.refresh_button = ttk.Button(self.status.master, text="Refresh Yahoo quotes", command=self._refresh_quotes)
        self.refresh_button.pack(side=tk.RIGHT)
        self.vars["product"].set(NOTE_PRODUCTS[1])
        self._refresh_groups()
        self._stock_changed(calculate=False)

    def _stock_changed(self, calculate=True):
        manual = STOCKS[self.vars["stock"].get()] is None
        if manual:
            for key, value in self._manual_values.items():
                self.vars[key].set(value)
            self._manual_values = {}
        elif not self._manual_values:
            self._manual_values = {key: self.vars[key].get() for key in self.quoted_entries}
        for entry in self.quoted_entries.values():
            entry.config(state=tk.NORMAL if manual else tk.DISABLED)
        self.refresh_button.config(state=tk.DISABLED if manual else tk.NORMAL)
        if calculate:
            self.calculate()

    def _refresh_quotes(self):
        self._refresh = True
        self.calculate()

    def _refresh_groups(self):
        product = self.vars["product"].get()
        # Re-packed after the terms, in order.
        anchor = self.terms_group
        self.autocall_group.pack_forget()
        self.phoenix_group.pack_forget()
        if product != NOTE_PRODUCTS[0]:
            self.autocall_group.pack(fill=tk.X, pady=(0, 2), after=anchor)
        if product == NOTE_PRODUCTS[2]:
            self.phoenix_group.pack(fill=tk.X, pady=(0, 2), after=self.autocall_group)

    def read(self):
        product = self.vars["product"].get()
        note, frequency = self._read_note(product)
        ticker = STOCKS[self.vars["stock"].get()]
        market = self._numbers("spot", "issuer_spread")
        if ticker is None:
            market |= self._numbers("volatility", "risk_free_rate", "dividend_yield")
        market["spot"] /= 100
        if market["spot"] <= 0 or market.get("volatility", 1.0) <= 0:
            raise ValueError("Spot and volatility must be positive.")
        extra = self._numbers("margin") | ({"skew": 0.0} if ticker else self._numbers("skew"))
        refresh, self._refresh = self._refresh, False
        if extra["skew"]:
            market["surface"] = LocalVolSurface(1.0, market["risk_free_rate"], market["dividend_yield"],
                                                market["volatility"], extra["skew"])
        return {"product": product, "note": note, "market": market, "frequency": frequency,
                "ticker": ticker, "refresh": refresh, "target": 1 - extra["margin"] / 100}

    def compute(self, inputs):
        note, market, ticker = inputs["note"], inputs["market"], inputs["ticker"]
        stock = None
        if ticker:
            if inputs["refresh"] or ticker not in self._stocks:
                self._stocks[ticker] = load_stock(ticker, inputs["refresh"])
            stock = self._stocks[ticker]
            market = market | stock.for_note(note.maturity)
        grid_size = dict(space_steps=600, steps_per_year=50)
        results = {"stock": stock, "market": market, "point": note_pde(note, greeks=True, **market, **grid_size),
                   "mc": note_mc(note, n_paths=50_000, steps_per_year=50, **market)}
        try:
            # A new issue is struck today, hence spot = 100% of the initial level.
            results["fair"] = fair_coupon(note, inputs["target"], **{**market, "spot": 1.0}, **grid_size)
        except ValueError as exc:
            results["fair"] = str(exc)
        grid = np.linspace(min(0.4, 0.8 * note.protection_barrier), 1.5, 221)
        results["grid"] = 100 * grid
        results["profile"] = note_pde(note, greeks=True, **{**market, "spot": grid}, **grid_size)
        return results

    def show(self, inputs, results):
        note, mc, market, stock = inputs["note"], results["mc"], results["market"], results["stock"]
        spot, price = 100 * inputs["market"]["spot"], 100 * results["point"]["price"]
        never_called = 1 - mc["call_probability"].sum()
        model = "Local volatility (skew)" if "surface" in market else "Flat volatility"
        fair = results["fair"]
        if not isinstance(fair, str):
            fair = f"{100 * fair * inputs['frequency']:.2f}% per year for a value of {100 * inputs['target']:g}% at issue"
        loss = mc["average_redemption_if_loss"]
        lines = [f"{inputs['product'].upper()}   T={note.maturity:g}y  coupon={100 * note.coupon * inputs['frequency']:g}%"
                 f"  barrier={100 * note.protection_barrier:g}%", f"{model} / PDE", "",
                 f"Price  {price:>12.4f}  % of notional   (Monte Carlo {100 * mc['price']:.3f}"
                 f" ± {196 * mc['standard_error']:.3f})",
                 self._greeks_lines(results["point"]), "", f"Fair coupon: {fair}",
                 f"Expected life {mc['expected_life']:.2f}y | never called {never_called:.1%} | "
                 f"capital loss {mc['loss_probability']:.1%}"
                 + ("" if np.isnan(loss) else f" (then repaid {100 * loss:.1f}% on average)")]
        if stock:
            lines[1:2] = self._stock_lines(stock, note, market)
        self._write("\n".join(lines))

        levels = {100 * note.protection_barrier: "tab:red"}
        levels.update({100 * x: "tab:green" for x in note.autocall_triggers if np.isfinite(x)})
        self._plot_greeks([("note", dict(color="tab:blue", linewidth=2), results["grid"], results["profile"])],
                          [(x, color, "--") for x, color in levels.items()] + [(spot, "black", "-.")])

        self._draw_note_payoff(note)
        self._draw_outcome(note, mc)

    def _stock_lines(self, stock, note, market):
        """Summary of the calibrated market; also fills the greyed-out inputs."""
        maturity, step = note.maturity, 0.01
        surface = market["surface"]
        skew = (surface.implied_vol_k(step, maturity) - surface.implied_vol_k(-step, maturity)) / (2 * step)
        if STOCKS[self.vars["stock"].get()] == stock.ticker:
            for key, value in (("volatility", market["volatility"]), ("skew", skew),
                               ("risk_free_rate", market["risk_free_rate"]), ("dividend_yield", market["dividend_yield"])):
                self.vars[key].set(f"{value:.4f}")
        initial = stock.spot / market["spot"]
        lines = [f"{stock.ticker} {stock.spot:.2f} USD, quotes of {stock.quote_time:%Y-%m-%d %H:%M} (New York)  |  "
                 f"initial {initial:.2f}, protection {initial * note.protection_barrier:.2f}",
                 f"Local volatility calibrated on options / PDE  |  error {100 * stock.rmse:.2f} vol points"]
        if maturity > stock.last_maturity + 0.1:
            lines.append(f"Caution: options stop at {stock.last_maturity:.1f}y, volatility is extrapolated beyond.")
        if stock.warning:
            lines.append(f"Caution: {stock.warning}")
        return lines


class BasketTab(_NoteInputs):
    """Options and notes on the worst or the best of two or three stocks."""

    first_chart = "Correlation, delta & vega"
    PATHS, BUMP_PATHS = 100_000, 40_000

    def __init__(self, parent):
        super().__init__(parent)
        self.result_text.config(height=17)
        self.outcome_figure, self.outcome_canvas = self._chart("Scenarios (risk-neutral)")
        self.history_figure, self.history_canvas = self._chart("Past year")
        self._stocks, self._closes = {}, {}  # caches, used by the worker thread only
        names = tuple(name for name, ticker in STOCKS.items() if ticker)
        self._choices("Underlyings", [("Stock 1", "stock1", names), ("Stock 2", "stock2", names),
                                      ("Stock 3", "stock3", (NO_STOCK, *names))])
        self.vars["stock2"].set(names[3])
        boxes = self._choices("Contract", [
            ("Basket", "basket", BASKETS), ("Product", "product", (*NOTE_PRODUCTS, *BASKET_OPTIONS)),
            ("Barrier observed", "monitoring", tuple(PROTECTIONS))])
        boxes["product"].bind("<<ComboboxSelected>>", lambda _event: self._refresh_groups())
        self.contract_group = boxes["product"].master
        self.vars["maturity"] = tk.StringVar(value="2")
        ttk.Label(self.contract_group, text="Maturity (years)").grid(row=3, column=0, sticky=tk.W, padx=6, pady=1)
        ttk.Entry(self.contract_group, textvariable=self.vars["maturity"], width=10).grid(
            row=3, column=1, sticky=tk.E, padx=6, pady=1)
        self.option_group = self._group("Option (% of initial)", [("Strike", "strike", "100")])
        self.note_group = self._group("Note (levels in % of initial)", [
            ("Observations per year", "frequency", "1"), ("Coupon (% per year)", "coupon", "10"),
            ("Protection barrier", "barrier", "60")])
        self._autocall_groups()
        source = self._choices("Correlation", [("Source", "source", CORRELATIONS)])["source"]
        source.bind("<<ComboboxSelected>>", lambda _event: self._refresh_correlation())
        self.correlation_entries = []
        ttk.Label(source.master, text="Pairs 1-2, 1-3, 2-3").grid(row=1, column=0, sticky=tk.W, padx=6, pady=1)
        pairs = ttk.Frame(source.master)
        pairs.grid(row=1, column=1, sticky=tk.E, padx=6, pady=1)
        for key in ("rho12", "rho13", "rho23"):
            self.vars[key] = tk.StringVar(value="0.5")
            entry = ttk.Entry(pairs, textvariable=self.vars[key], width=5)
            entry.pack(side=tk.LEFT)
            self.correlation_entries.append(entry)
        self.issuer_group = self._group("Issuer", [
            ("Issuer spread", "issuer_spread", "0.01"), ("Seller margin (%)", "margin", "2")])
        self._action()
        self._refresh = False
        ttk.Button(self.status.master, text="Refresh Yahoo quotes", command=self._refresh_quotes).pack(side=tk.RIGHT)
        self.vars["product"].set(NOTE_PRODUCTS[1])
        self._refresh_groups()
        self._refresh_correlation()
        self._write("Choose two or three stocks, then Calculate. Quotes are downloaded from Yahoo Finance.")

    def _refresh_quotes(self):
        self._refresh = True
        self.calculate()

    def _refresh_correlation(self):
        manual = self.vars["source"].get() == CORRELATIONS[1]
        for entry in self.correlation_entries:
            entry.config(state=tk.NORMAL if manual else tk.DISABLED)

    def _refresh_groups(self):
        product = self.vars["product"].get()
        shown = [(self.option_group, product in BASKET_OPTIONS), (self.note_group, product in NOTE_PRODUCTS),
                 (self.autocall_group, product in NOTE_PRODUCTS[1:]), (self.phoenix_group, product == NOTE_PRODUCTS[2])]
        anchor = self.contract_group
        for group, visible in shown:
            group.pack_forget()
            if visible:
                group.pack(fill=tk.X, pady=(0, 2), after=anchor)
                anchor = group

    def read(self):
        tickers = [STOCKS.get(self.vars[key].get()) for key in ("stock1", "stock2", "stock3")]
        tickers = [t for t in tickers if t]
        if len(set(tickers)) < len(tickers):
            raise ValueError("Choose different stocks.")
        product = self.vars["product"].get()
        inputs = {"tickers": tickers, "product": product, "basket": self.vars["basket"].get(), "correlation": None,
                  "maturity": self._numbers("maturity")["maturity"]}
        if inputs["maturity"] <= 0:
            raise ValueError("Maturity must be positive.")
        if self.vars["source"].get() == CORRELATIONS[1]:
            rho = self._numbers("rho12", "rho13", "rho23")
            matrix = np.array([[1, rho["rho12"], rho["rho13"]], [rho["rho12"], 1, rho["rho23"]],
                               [rho["rho13"], rho["rho23"], 1]])
            inputs["correlation"] = correlation_matrix(matrix[:len(tickers), :len(tickers)], len(tickers))
        if product in BASKET_OPTIONS:
            inputs["strike"] = self._numbers("strike")["strike"] / 100
            if inputs["strike"] <= 0:
                raise ValueError("Strike must be positive.")
        else:
            inputs["note"], inputs["frequency"] = self._read_note(product)
            if inputs["note"].monitoring == "continuous" and inputs["basket"] == "best-of":
                raise ValueError("A best-of barrier can only be observed at maturity.")
            issuer = self._numbers("issuer_spread", "margin")
            inputs["spread"], inputs["target"] = issuer["issuer_spread"], 1 - issuer["margin"] / 100
        inputs["refresh"], self._refresh = self._refresh, False
        return inputs

    def compute(self, inputs):
        tickers, basket, maturity = inputs["tickers"], inputs["basket"], inputs["maturity"]
        for t in tickers:
            if inputs["refresh"] or t not in self._stocks:
                self._stocks[t] = load_stock(t, inputs["refresh"])
        stocks = [self._stocks[t] for t in tickers]
        key = tuple(tickers)
        if inputs["refresh"] or key not in self._closes:
            self._closes[key] = load_closes(tickers)
        closes = self._closes[key]
        rate, assets = basket_assets(stocks, maturity)
        matrix = historical_correlation(closes) if inputs["correlation"] is None else inputs["correlation"]
        results = {"stocks": stocks, "closes": closes, "assets": assets, "matrix": matrix, "rate": rate}

        if "note" in inputs:
            note, spread = inputs["note"], inputs["spread"]

            def full(assets, matrix, n_paths):
                return basket_note(basket, note, assets, matrix, rate, spread, n_paths=n_paths)
            try:
                results["fair"] = basket_fair_coupon(basket, note, assets, matrix, rate, spread,
                                                     target=inputs["target"], n_paths=self.PATHS)
            except ValueError as exc:
                results["fair"] = str(exc)
        else:
            contract = (basket, BASKET_OPTIONS[inputs["product"]], inputs["strike"], maturity)
            results["closed_form"] = basket_option_bs(*contract, assets, matrix, rate)

            def full(assets, matrix, n_paths):
                return basket_option(*contract, assets, matrix, rate, n_paths=n_paths)
        results["mc"] = full(assets, matrix, self.PATHS)

        def price(assets, matrix):
            return full(assets, matrix, self.BUMP_PATHS)["price"]
        results["greeks"] = basket_sensitivities(price, assets, matrix)
        results["rho_grid"] = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 0.95])
        results["rho_curve"] = np.array([price(assets, rho) for rho in results["rho_grid"]])
        return results

    def show(self, inputs, results):
        stocks, matrix, mc, greeks = results["stocks"], results["matrix"], results["mc"], results["greeks"]
        n, note = len(stocks), inputs.get("note")
        if inputs["correlation"] is None:
            for key, (i, j) in (("rho12", (0, 1)), ("rho13", (0, 2)), ("rho23", (1, 2))):
                self.vars[key].set(f"{matrix[i, j]:.2f}" if j < n else "")
        average = matrix[np.triu_indices(n, 1)].mean()

        lines = [f"{inputs['basket'].upper()} {inputs['product'].upper()}   T={inputs['maturity']:g}y   "
                 + " / ".join(s.ticker for s in stocks),
                 "Local volatilities calibrated on options, correlated Monte Carlo", "",
                 f"Price  {100 * mc['price']:.3f} ± {196 * mc['standard_error']:.3f} % of notional"]
        if note is None:
            lines[-1] += f"   (Black-Scholes without skew: {100 * results['closed_form']:.3f})"
        lines += ["", f"{'Stock':<8}{'Spot USD':>10}{'Vol':>8}{'Div.':>8}{'Fit err.':>10}{'Delta/1%':>11}{'Vega/pt':>10}   Quotes (New York)"]
        for stock, asset, delta, vega in zip(stocks, results["assets"], greeks["delta"], greeks["vega"]):
            lines.append(f"{stock.ticker:<8}{stock.spot:>10.2f}{asset.volatility:>8.1%}{asset.dividend_yield:>8.1%}"
                         f"{100 * stock.rmse:>10.2f}{delta:>11.3f}{vega:>10.3f}   {stock.quote_time:%Y-%m-%d %H:%M}")
        lines += ["", f"Correlation +1 point: {greeks['correlation']:+.3f} % of notional   (average used {average:.2f})"]
        if note is not None:
            fair = results["fair"]
            if not isinstance(fair, str):
                fair = f"{100 * fair * inputs['frequency']:.2f}% per year for a value of {100 * inputs['target']:g}% at issue"
            loss = mc["average_redemption_if_loss"]
            lines += [f"Fair coupon: {fair}",
                      f"Expected life {mc['expected_life']:.2f}y | capital loss {mc['loss_probability']:.1%}"
                      + ("" if np.isnan(loss) else f" (then repaid {100 * loss:.1f}% on average)")]
        shortest = min(s.last_maturity for s in stocks)
        if inputs["maturity"] > shortest + 0.1:
            lines.append(f"Caution: options stop at {shortest:.1f}y, volatility is extrapolated beyond.")
        lines += [f"Caution: {s.ticker}: {s.warning}" for s in stocks if s.warning]
        self._write("\n".join(lines))

        self.greeks_figure.clear()
        curve, deltas, vegas = self.greeks_figure.subplots(1, 3, width_ratios=[1.6, 1, 1])
        curve.plot(results["rho_grid"], 100 * results["rho_curve"], "o-", color="tab:blue", label="Same correlation for all pairs")
        curve.plot(average, 100 * mc["price"], "D", color="tab:red", label="Correlation used")
        curve.set(xlabel="Correlation", title="Price (% of notional)")
        curve.legend(fontsize=9)
        tickers = [s.ticker for s in stocks]
        deltas.bar(tickers, greeks["delta"], color="tab:blue")
        deltas.set_title("Delta (per 1% of spot)")
        vegas.bar(tickers, greeks["vega"], color="tab:orange")
        vegas.set_title("Vega (per vol point)")
        for ax in (deltas, vegas):
            ax.axhline(0, color="black", linewidth=0.8)
        for ax in (curve, deltas, vegas):
            ax.grid(alpha=0.3)
        self.greeks_canvas.draw_idle()

        label = "Worst stock" if inputs["basket"] == "worst-of" else "Best stock"
        if note is not None:
            self._draw_note_payoff(note, label)
            self._draw_outcome(note, mc)
        else:
            self.payoff_figure.clear()
            ax, final = self.payoff_figure.add_subplot(111), np.linspace(0.2, 2.0, 1801)
            sign = 1 if BASKET_OPTIONS[inputs["product"]] == "call" else -1
            ax.plot(100 * final, 100 * np.maximum(sign * (final - inputs["strike"]), 0), linewidth=2)
            ax.set(xlabel=f"{label}, final level (% of initial)", ylabel="Payoff (% of notional)", title="Payoff at maturity")
            ax.grid(alpha=0.3)
            self.payoff_canvas.draw_idle()
            self.outcome_figure.clear()
            self.outcome_figure.text(0.5, 0.5, f"Probability of exercise: {mc['exercise_probability']:.1%}", ha="center", fontsize=14)
            self.outcome_canvas.draw_idle()

        self.history_figure.clear()
        ax = self.history_figure.add_subplot(111)
        closes = 100 * results["closes"] / results["closes"].iloc[0]
        for ticker in closes:
            ax.plot(closes.index, closes[ticker], linewidth=1.3, label=ticker)
        extreme = closes.min(axis=1) if inputs["basket"] == "worst-of" else closes.max(axis=1)
        ax.plot(closes.index, extreme, color="black", linestyle=":", linewidth=1.5, label=label)
        ax.set(ylabel="100 = one year ago", title="Adjusted closes used for the historical correlation")
        ax.grid(alpha=0.3)
        ax.legend()
        self.history_canvas.draw_idle()


class StructuredProductsGUI:
    def __init__(self, root):
        self.root = root
        root.title("Structured Products — Pricing & Greeks")
        root.geometry("1320x900")
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        self.barrier_tab = BarrierTab(self.notebook)
        self.digital_tab = DigitalTab(self.notebook)
        self.note_tab = NoteTab(self.notebook)
        self.basket_tab = BasketTab(self.notebook)
        notes = ttk.Frame(self.notebook)
        text = tk.Text(notes, wrap=tk.WORD, font=("Helvetica", 14), padx=20, pady=15)
        text.insert("1.0", NOTES)
        text.config(state=tk.DISABLED)
        text.pack(fill=tk.BOTH, expand=True)
        self.notebook.add(self.barrier_tab, text="Barrier options")
        self.notebook.add(self.digital_tab, text="Digital options")
        self.notebook.add(self.note_tab, text="Reverse convertibles & autocalls")
        self.notebook.add(self.basket_tab, text="Worst-of & best-of")
        self.notebook.add(notes, text="Model notes")
        HelpBubbles(root)
        self.barrier_tab.calculate()
        self.digital_tab.calculate()
        self.note_tab.calculate()


def main():
    root = tk.Tk()
    StructuredProductsGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
