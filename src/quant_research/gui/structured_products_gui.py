"""Pricing and risk GUI for barrier and digital options."""

from __future__ import annotations

import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from quant_research.pricing.barrier_models import (
    BARRIER_TYPES,
    LocalVolSurface,
    barrier_bs_price,
    barrier_greeks,
    barrier_mc_price,
    is_knocked,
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

GREEKS

Vega is per volatility point, theta per calendar day, rho per 1% of rate.
Barrier Greeks are computed by bump-and-reprice. Near the barrier the bump is one-sided, so it never mixes the live option and the knocked one. Delta really jumps at the barrier: the gap in the curves is not a numerical error.
Vega moves the whole volatility level (Heston: initial and long-run volatility together). Monte Carlo gamma remains noisy: prefer the closed form or the PDE when available.
"""


class _ProductTab(ttk.Frame):
    """Inputs on the left, results and charts on the right."""

    def __init__(self, parent):
        super().__init__(parent)
        self.vars = {}
        self._executor = ThreadPoolExecutor(max_workers=1)
        self.inputs = ttk.Frame(self)
        self.inputs.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 5), pady=10)
        right = ttk.Frame(self)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(5, 10), pady=10)
        self.result_text = tk.Text(right, height=13, wrap=tk.WORD, state=tk.DISABLED, font=("Menlo", 12))
        self.result_text.pack(fill=tk.X)
        self.charts = ttk.Notebook(right)
        self.charts.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        self.greeks_figure, self.greeks_canvas = self._chart("Price & Greeks vs spot")
        self.payoff_figure, self.payoff_canvas = self._chart("Payoff at maturity")

    def _chart(self, title):
        frame = ttk.Frame(self.charts)
        self.charts.add(frame, text=title)
        figure = Figure(figsize=(9, 5.5), dpi=100, layout="constrained")
        canvas = FigureCanvasTkAgg(figure, master=frame)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        return figure, canvas

    def _group(self, title, fields):
        box = ttk.LabelFrame(self.inputs, text=title)
        box.pack(fill=tk.X, pady=(0, 8))
        for row, (label, key, default) in enumerate(fields):
            self.vars[key] = tk.StringVar(value=default)
            ttk.Label(box, text=label).grid(row=row, column=0, sticky=tk.W, padx=6, pady=3)
            ttk.Entry(box, textvariable=self.vars[key], width=10).grid(row=row, column=1, sticky=tk.E, padx=6, pady=3)
        box.columnconfigure(0, weight=1)
        return box

    def _choices(self, title, fields):
        box = ttk.LabelFrame(self.inputs, text=title)
        box.pack(fill=tk.X, pady=(0, 8))
        boxes = {}
        for row, (label, key, values) in enumerate(fields):
            self.vars[key] = tk.StringVar(value=values[0])
            ttk.Label(box, text=label).grid(row=row, column=0, sticky=tk.W, padx=6, pady=3)
            boxes[key] = ttk.Combobox(box, textvariable=self.vars[key], values=values, state="readonly", width=20)
            boxes[key].grid(row=row, column=1, sticky=tk.E, padx=6, pady=3)
        box.columnconfigure(0, weight=1)
        return boxes

    def _action(self):
        self.button = ttk.Button(self.inputs, text="Calculate price & Greeks", command=self.calculate)
        self.button.pack(fill=tk.X, pady=4)
        self.status = ttk.Label(self.inputs, text="")
        self.status.pack(anchor=tk.W)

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

    @staticmethod
    def _greeks_lines(greeks):
        return "\n".join(f"{name.capitalize():<7}{greeks[name] * factor:>12.6f}  {unit}"
                         for name, (factor, unit) in UNITS.items() if name != "price")

    def _plot_greeks(self, curves, verticals):
        """``curves`` is a list of (label, style dict, spots, greeks dict)."""
        self.greeks_figure.clear()
        axes = self.greeks_figure.subplots(2, 3)
        for ax, (name, (factor, unit)) in zip(axes.flat, UNITS.items()):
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
                box.pack(fill=tk.X, pady=(0, 8), **options)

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


class StructuredProductsGUI:
    def __init__(self, root):
        self.root = root
        root.title("Barrier & Digital Options — Pricing & Greeks")
        root.geometry("1320x860")
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        self.barrier_tab = BarrierTab(self.notebook)
        self.digital_tab = DigitalTab(self.notebook)
        notes = ttk.Frame(self.notebook)
        text = tk.Text(notes, wrap=tk.WORD, font=("Helvetica", 14), padx=20, pady=15)
        text.insert("1.0", NOTES)
        text.config(state=tk.DISABLED)
        text.pack(fill=tk.BOTH, expand=True)
        self.notebook.add(self.barrier_tab, text="Barrier options")
        self.notebook.add(self.digital_tab, text="Digital options")
        self.notebook.add(notes, text="Model notes")
        self.barrier_tab.calculate()
        self.digital_tab.calculate()


def main():
    root = tk.Tk()
    StructuredProductsGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
