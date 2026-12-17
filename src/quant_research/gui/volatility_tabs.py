"""Two tabs of the volatility GUI: try the parameters of a model, and price with each model."""

from __future__ import annotations

import tkinter as tk
from dataclasses import fields
from tkinter import messagebox, ttk

import numpy as np

from quant_research.data.loaders.stock_market import (
    PRICING_MODELS, US_LARGE_CAPS, basket_assets, historical_correlation, load_closes, load_stock,
)
from quant_research.models.volatility.fourier import MODELS
from quant_research.pricing.autocallable_models import athena, phoenix, reverse_convertible
from quant_research.pricing.basket_models import BASKETS, basket_note, basket_option

# Parameter -> (label, slider range). Only what can be read on a smile.
SLIDERS = {
    "volatility": ("Volatility", 0.05, 1.0), "v0": ("Initial variance v0", 0.002, 0.6),
    "kappa": ("Mean reversion κ", 0.05, 15.0), "theta": ("Long-run variance θ", 0.002, 0.6),
    "xi": ("Vol of variance ξ", 0.05, 4.0), "rho": ("Spot/vol correlation ρ", -0.99, 0.5),
    "jump_intensity": ("Jumps per year", 0.0, 8.0), "jump_mean": ("Average log-jump", -0.6, 0.2),
    "jump_volatility": ("Jump std deviation", 0.005, 0.5),
}
NO_STOCK = "None"
TICKERS = {"S&P 500 (SPY)": "SPY", **{f"{name} ({ticker})": ticker for ticker, name in US_LARGE_CAPS.items()}}
STOCKS = {NO_STOCK: None, **TICKERS}
OPTIONS = {"Call option": "call", "Put option": "put"}
NOTES = ("Reverse convertible", "Athena (autocall)", "Phoenix (autocall)")


class StockBar(ttk.Frame):
    """Top line of a tab: choose a stock, and everything the tab needs is loaded and computed.

    ``load(refresh=False, path=None)`` is called when a choice is made.
    """

    def __init__(self, parent, tickers, load, years=False, snapshots=None):
        super().__init__(parent)
        self.tickers = tickers
        ttk.Label(self, text="Stock").pack(side=tk.LEFT, padx=(4, 4))
        self.stock = tk.StringVar()
        boxes = [ttk.Combobox(self, textvariable=self.stock, values=tuple(tickers), state="readonly", width=26)]
        self.period = tk.StringVar(value="5 years")
        if years:
            boxes.append(ttk.Combobox(self, textvariable=self.period, state="readonly", width=8,
                                      values=("2 years", "3 years", "5 years", "10 years")))
        for box in boxes:
            box.pack(side=tk.LEFT, padx=(0, 8))
            box.bind("<<ComboboxSelected>>", lambda _event: self.stock.get() and load())
        self.refresh = ttk.Button(self, text="Refresh Yahoo data", command=lambda: self.stock.get() and load(refresh=True))
        self.refresh.pack(side=tk.LEFT)
        self.boxes, self.buttons = boxes, [self.refresh]
        if snapshots is not None:
            self.buttons.append(ttk.Button(self, text="Open snapshot…", command=snapshots))
            self.buttons[-1].pack(side=tk.LEFT, padx=8)
        self.status = ttk.Label(self, text="Choose a stock: its data is downloaded from Yahoo.")
        self.status.pack(side=tk.LEFT, padx=8)

    @property
    def ticker(self):
        return self.tickers.get(self.stock.get(), self.stock.get())

    @property
    def years(self):
        return int(self.period.get().split()[0])

    def display(self, ticker, years):
        """Show what is on screen, for example after a failed or a manual load."""
        self.stock.set(next((name for name, t in self.tickers.items() if t == ticker), ticker))
        self.period.set(f"{years} years")

    def enable(self, enabled):
        for box in self.boxes:
            box.config(state="readonly" if enabled else tk.DISABLED)
        for button in self.buttons:
            button.config(state=tk.NORMAL if enabled else tk.DISABLED)


class ModelLab(ttk.Frame):
    """Move the parameters of a model and watch its smile against the market."""

    def __init__(self, parent, make_chart):
        super().__init__(parent)
        self.smiles = self.atm = None
        self.calibrated = {}
        self._pending = None
        left = ttk.Frame(self)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=8)
        ttk.Label(left, text="Model").pack(anchor=tk.W)
        self.name = tk.StringVar(value="Heston")
        box = ttk.Combobox(left, textvariable=self.name, values=tuple(MODELS), state="readonly", width=20)
        box.pack(fill=tk.X, pady=(0, 8))
        box.bind("<<ComboboxSelected>>", lambda _event: self.reset())
        self.panel = ttk.Frame(left)
        self.panel.pack(fill=tk.X)
        ttk.Button(left, text="Back to calibrated values", command=self.reset).pack(fill=tk.X, pady=8)
        self.error = ttk.Label(left, text="", font=("Menlo", 12), justify=tk.LEFT)
        self.error.pack(anchor=tk.W)
        right = ttk.Frame(self)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.figure, self.canvas = make_chart(right)

    def load(self, results):
        self.smiles, self.atm, self.calibrated = results["smiles"], results["atm"], results["models"]
        self.reset()

    def reset(self):
        if self.smiles is None:
            return
        for child in self.panel.winfo_children():
            child.destroy()
        self.values = {}
        model = self.calibrated[self.name.get()]
        for name in (f.name for f in fields(model)):
            label, low, high = SLIDERS[name]
            value = getattr(model, name)
            row = ttk.Frame(self.panel)
            row.pack(fill=tk.X, pady=2)
            self.values[name] = tk.DoubleVar(value=value)
            text = ttk.Label(row, text=f"{label}: {value:.3f}")
            text.pack(anchor=tk.W)
            ttk.Scale(row, variable=self.values[name], from_=min(low, value), to=max(high, value), length=230,
                      command=lambda v, t=text, n=label: self._moved(t, n, v)).pack(fill=tk.X)
        self.draw()

    def _moved(self, text, label, value):
        text.config(text=f"{label}: {float(value):.3f}")
        # Redraw once the slider pauses, not at every pixel.
        if self._pending:
            self.after_cancel(self._pending)
        self._pending = self.after(40, self.draw)

    def model(self):
        return MODELS[self.name.get()](**{k: v.get() for k, v in self.values.items()})

    def draw(self):
        self._pending = None
        if self.smiles is None:
            return
        model, reference = self.model(), self.calibrated[self.name.get()]
        count = len(self.atm)
        rows = np.unique(np.round(np.linspace(0, count - 1, min(3, count))).astype(int))
        self.figure.clear()
        axes = np.atleast_1d(self.figure.subplots(1, len(rows)))
        lines = ["RMSE (vol points)", f"{'Maturity':<10}{'yours':>7}{'calib.':>8}"]
        for ax, i in zip(axes, rows):
            row = self.atm.iloc[i]
            market = self.smiles[self.smiles["maturity"] == row["maturity"]]
            k = market["k"].to_numpy()
            grid = np.linspace(k.min(), k.max(), 60)
            ax.plot(k, 100 * market["iv"], "o", ms=3, color="black", label="Market")
            ax.plot(grid, 100 * reference.implied_vol(grid, row["maturity"]), color="gray", ls="--", label="Calibrated")
            ax.plot(grid, 100 * model.implied_vol(grid, row["maturity"]), color="tab:red", lw=2, label="Your parameters")
            ax.set(title=f"{row['expiry']} ({row['maturity'] * 365:.0f} days)", xlabel="ln(K/F)")
            ax.grid(alpha=0.3)
            mine, best = (100 * np.sqrt(np.mean((m.implied_vol(k, row["maturity"]) - market["iv"]) ** 2))
                          for m in (model, reference))
            lines.append(f"{row['expiry']:<10}{mine:>7.2f}{best:>8.2f}")
        axes[0].set_ylabel("Implied volatility (%)")
        axes[0].legend(fontsize=9)
        self.error.config(text="\n".join(lines))
        self.canvas.draw_idle()


class ModelPricing(ttk.Frame):
    """Price one product under every model calibrated on the same quotes."""

    PATHS, STEPS = 40_000, 100

    def __init__(self, parent, run, make_chart, make_textbox, write):
        super().__init__(parent)
        self._run, self._write = run, write
        self._stocks, self._closes = {}, {}  # caches, used by the worker thread only
        self.vars = {}
        left = ttk.Frame(self)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=4)
        right = ttk.Frame(self)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.text = make_textbox(right, 13)
        self.figure, self.canvas = make_chart(right)

        self._menu(left, "Stock 1", "stock1", tuple(TICKERS))
        self._menu(left, "Stock 2", "stock2", tuple(STOCKS))
        self._menu(left, "Stock 3", "stock3", tuple(STOCKS))
        self._menu(left, "Basket", "basket", BASKETS)
        self._menu(left, "Product", "product", (*OPTIONS, *NOTES)).bind(
            "<<ComboboxSelected>>", lambda _event: self._refresh())
        self._entry(left, "Maturity (years)", "maturity", "1")
        self.option_fields = ttk.Frame(left)
        self._entry(self.option_fields, "Strike (% of initial)", "strike", "100")
        self.note_fields = ttk.Frame(left)
        for label, key, value in (("Coupon (% per year)", "coupon", "10"), ("Observations per year", "frequency", "2"),
                                  ("Protection barrier (%)", "barrier", "70"), ("Issuer spread", "spread", "0.01")):
            self._entry(self.note_fields, label, key, value)
        self.continuous = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.note_fields, text="Barrier watched continuously", variable=self.continuous).pack(anchor=tk.W)
        self.model_fields = ttk.LabelFrame(left, text="Models")
        self.model_fields.pack(fill=tk.X, pady=4)
        self.chosen = {name: tk.BooleanVar(value=True) for name in PRICING_MODELS}
        for name, var in self.chosen.items():
            ttk.Checkbutton(self.model_fields, text=name, variable=var).pack(anchor=tk.W)
        self._entry(self.model_fields, "LSV mixing η", "mixing", "0.5")
        self._entry(left, "Correlation (blank = 1y history)", "correlation", "")
        self.common = tk.BooleanVar(value=False)
        ttk.Checkbutton(left, text="Stocks jump together (Merton, Bates)", variable=self.common).pack(anchor=tk.W)
        self.button = ttk.Button(left, text="Price with the models", command=self.calculate)
        self.button.pack(fill=tk.X, pady=4)
        self.refresh = ttk.Button(left, text="Refresh Yahoo quotes", command=lambda: self.calculate(refresh=True))
        self.refresh.pack(anchor=tk.E)
        self._refresh()
        self._write(self.text, "Choose stock 1 and a product, then 'Price with the models'. Add stock 2 and stock 3 for a "
                               "worst-of or best-of. All models are calibrated on the same quotes: price gaps are model risk.")

    def _menu(self, parent, label, key, values):
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=1)
        ttk.Label(row, text=label).pack(side=tk.LEFT)
        self.vars[key] = tk.StringVar(value=values[0])
        box = ttk.Combobox(row, textvariable=self.vars[key], values=values, state="readonly", width=20)
        box.pack(side=tk.RIGHT)
        return box

    def _entry(self, parent, label, key, value):
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=1)
        ttk.Label(row, text=label).pack(side=tk.LEFT, padx=(0, 8))
        self.vars[key] = tk.StringVar(value=value)
        ttk.Entry(row, textvariable=self.vars[key], width=8).pack(side=tk.RIGHT)

    def _refresh(self):
        option = self.vars["product"].get() in OPTIONS
        for frame, visible in ((self.option_fields, option), (self.note_fields, not option)):
            frame.pack_forget()
            if visible:
                frame.pack(fill=tk.X, before=self.model_fields)

    def read(self):
        def number(key):
            try:
                return float(self.vars[key].get().replace(",", "."))
            except ValueError:
                raise ValueError(f"{key} is not a number.") from None

        product, maturity = self.vars["product"].get(), number("maturity")
        if not 0 < maturity <= 10:
            raise ValueError("Maturity must lie between 0 and 10 years.")
        tickers = [t for t in (STOCKS[self.vars[k].get()] for k in ("stock1", "stock2", "stock3")) if t]
        if len(set(tickers)) < len(tickers):
            raise ValueError("Choose different stocks.")
        names = [name for name, var in self.chosen.items() if var.get()]
        if not names:
            raise ValueError("Choose at least one model.")
        out = dict(product=product, maturity=maturity, basket=self.vars["basket"].get(), tickers=tickers, names=names,
                   mixing=number("mixing"), common=self.common.get(),
                   correlation=number("correlation") if self.vars["correlation"].get().strip() else None)
        if out["mixing"] < 0:
            raise ValueError("The LSV mixing must be non-negative.")
        if product in OPTIONS:
            out["strike"] = number("strike") / 100
            return out
        frequency = number("frequency")
        if frequency < 1 or frequency != int(frequency):
            raise ValueError("Observations per year must be a whole number, 1 or more.")
        terms = dict(maturity=maturity, coupon=number("coupon") / 100, barrier=number("barrier") / 100,
                     frequency=int(frequency), monitoring="continuous" if self.continuous.get() else "maturity")
        if product == NOTES[0]:
            out["note"] = reverse_convertible(**terms)
        else:
            make = athena if product == NOTES[1] else phoenix
            out["note"] = make(**terms, first_call=min(1.0, maturity))
        if out["note"].monitoring == "continuous" and len(tickers) > 1 and out["basket"] == "best-of":
            raise ValueError("A best-of barrier can only be observed at maturity.")
        out["spread"] = number("spread")
        return out

    def calculate(self, refresh=False):
        try:
            inputs = self.read() | {"refresh": refresh}
        except ValueError as exc:
            messagebox.showerror("Invalid input", str(exc))
            return
        self._run(lambda: self.compute(inputs), f"Loading {', '.join(inputs['tickers'])} and pricing with each model…", self.show)

    def compute(self, inputs):
        tickers = tuple(inputs["tickers"])
        for t in tickers:
            if inputs["refresh"] or t not in self._stocks:
                self._stocks[t] = load_stock(t, inputs["refresh"])
        stocks = [self._stocks[t] for t in tickers]
        correlation = inputs["correlation"]
        if len(stocks) == 1:
            correlation = 1.0
        elif correlation is None:
            if tickers not in self._closes:
                self._closes[tickers] = load_closes(tickers)
            correlation = historical_correlation(self._closes[tickers])
        # With one stock the worst and the best are the stock itself.
        basket = inputs["basket"] if len(stocks) > 1 else "worst-of"
        rows = []
        for name in inputs["names"]:
            rate, assets = basket_assets(stocks, inputs["maturity"], name, inputs["mixing"])
            settings = dict(n_paths=self.PATHS, steps_per_year=self.STEPS, common_jumps=inputs["common"])
            if "note" in inputs:
                mc = basket_note(basket, inputs["note"], assets, correlation, rate, inputs["spread"], **settings)
                extra = mc["loss_probability"]
            else:
                mc = basket_option(basket, OPTIONS[inputs["product"]], inputs["strike"], inputs["maturity"], assets,
                                   correlation, rate, **settings)
                extra = mc["exercise_probability"]
            rows.append((name, 100 * mc["price"], 196 * mc["standard_error"], extra))
        return dict(inputs=inputs, stocks=stocks, correlation=correlation, rows=rows)

    def show(self, results):
        inputs, rows, stocks = results["inputs"], results["rows"], results["stocks"]
        basket = f"{inputs['basket']} " if len(stocks) > 1 else ""
        extra = "P(loss)" if "note" in inputs else "P(exercise)"
        lines = [f"{basket}{inputs['product']}".upper() + f"   T={inputs['maturity']:g}y   "
                 + " / ".join(f"{s.ticker} ({s.quote_time:%Y-%m-%d})" for s in stocks)]
        if len(stocks) > 1:
            matrix = np.array(results["correlation"], dtype=float)
            values = [matrix] if matrix.ndim == 0 else matrix[np.triu_indices(len(stocks), 1)]
            lines.append("Correlation of the spot shocks: " + ", ".join(f"{v:.2f}" for v in values))
        lines += ["", f"{'Model':<18}{'Price (%)':>10}{'± 95%':>8}{extra:>13}"]
        lines += [f"{name:<18}{price:>10.2f}{error:>8.2f}{p:>13.1%}" for name, price, error, p in rows]
        longest = min(s.last_maturity for s in stocks)
        if inputs["maturity"] > longest + 0.1:
            lines.append(f"Caution: options stop at {longest:.1f}y, the models extrapolate beyond.")
        lines += [f"Caution: {s.ticker}: {s.warning}" for s in stocks if s.warning]
        self._write(self.text, "\n".join(lines))

        self.figure.clear()
        prices, smiles = self.figure.subplots(1, 2, width_ratios=[1, 1.2])
        names = [r[0] for r in rows]
        y = np.arange(len(rows))
        prices.errorbar([r[1] for r in rows], y, xerr=[r[2] for r in rows], fmt="o", ms=8, capsize=4, color="tab:blue")
        prices.set_yticks(y, names)
        prices.invert_yaxis()
        prices.set(title="Price and Monte Carlo error", xlabel="% of notional")
        # Why the prices differ: the smile each model gives to stock 1.
        stock, maturity = stocks[0], inputs["maturity"]
        k = np.linspace(-0.4, 0.3, 60)
        smiles.plot(k, 100 * stock.for_note(maturity)["surface"].implied_vol_k(k, maturity), color="black", lw=2,
                    label="Market surface (local vol, LSV)")
        for name in names:
            if name in ("Merton", "Heston", "Bates"):
                smiles.plot(k, 100 * stock.model(name).implied_vol(k, maturity), label=name)
            elif name == "Black-Scholes":
                smiles.axhline(100 * stock.asset(maturity, name).volatility, color="gray", ls="--", label=name)
        smiles.set(title=f"{stock.ticker}: smile at {maturity:g} year(s)", xlabel="ln(K/F)", ylabel="Implied volatility (%)")
        smiles.legend(fontsize=9)
        for ax in (prices, smiles):
            ax.grid(alpha=0.3)
        self.canvas.draw_idle()
