"""Volatility models GUI: market smile, calibration, surface, pricing with each model and GARCH."""

from __future__ import annotations

import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from quant_research.data.loaders.stock_market import DATA, latest_quotes, price_history, recent_closes
from quant_research.data.providers.yfinance_options import load_option_snapshot
from quant_research.gui.help_bubbles import HelpBubbles
from quant_research.gui.volatility_tabs import TICKERS, ModelLab, ModelPricing, StockBar
from quant_research.models.volatility.fourier import MODELS, calibrate, fit_errors
from quant_research.models.volatility.garch import fit_garch
from quant_research.models.volatility.historical import (
    bic, fit_merton, normal_log_likelihood,
)
from quant_research.models.volatility.implied import (
    atm_term_structure, build_smiles, thin_smiles,
)
from quant_research.models.volatility.local_vol import calibrate_ssvi
from quant_research.models.volatility.sabr import calibrate_sabr

COLORS = dict(zip([*MODELS, "SABR", "SSVI"],
                  ["tab:gray", "tab:orange", "tab:blue", "tab:red", "tab:green", "tab:purple"]))

DEFAULT = "SPY"  # opened at the start, if it has been downloaded before

NOTES = """HOW TO USE IT
Each tab has its own stock: choose one in the list and the tab loads its data, then calibrates what it needs. The other tabs do not change, so two stocks can be compared. The list contains the S&P 500 (SPY), ten large US stocks and any other ticker already downloaded.
Today's quotes are used when they have already been downloaded, otherwise they are downloaded. If Yahoo has no usable quotes, the last good ones are used and the tab says so. "Refresh Yahoo data" forces a new download; "Open snapshot" reopens the quotes of a past day.

DATA
Option chains come from Yahoo Finance: free, delayed, and often without bids outside US market hours. Every download is saved in 00_Data/raw, so a session can be reopened later. Equity and ETF options (SPY, AAPL...) are American: their early-exercise premium is estimated with a binomial tree and removed, because the models are European. Index symbols starting with ^ are treated as European. The interest rate is the 13-week T-bill yield for every maturity.
The forward of each maturity is implied by put-call parity, so it already contains the dividends expected by the market.

MODELS
Black-Scholes: one volatility for everything. It is the benchmark to beat.
Merton: adds jumps. Steep short-term smile, which flattens too fast with maturity.
Heston: stochastic variance, correlated with the spot. Good for medium and long maturities, too flat for very short ones.
Bates: Heston plus jumps. More parameters, so a better fit is expected and is not in itself a proof of quality.
SABR: one independent smile per maturity (beta = 1). An interpolation tool: no link between maturities.
SSVI: arbitrage-free surface, used to compute the Dupire local volatility.
RMSE is in volatility points, on the quotes used for the calibration.

MODEL LAB
Move the sliders to see what each parameter does to the smile at a short, a medium and a long maturity. Heston: rho tilts the smile, the vol of variance bends it, kappa decides how fast it flattens with maturity. Merton: jumps act mostly on short maturities.

PRICING WITH THE MODELS
The same product under models calibrated on the same quotes. Choose stock 1, and add one or two others for a worst-of or a best-of. Correlated Monte Carlo, 100 steps per year; levels in % of the initial spot, no seller margin.
Local volatility and LSV reproduce the whole surface; the other models only approximate it, so part of the price gaps comes from the fit and the rest from the dynamics. Differences smaller than the Monte Carlo error mean nothing.
LSV mixing: 0 is pure local volatility, 1 keeps the whole vol of variance of Heston.
The correlation is that of the spot shocks. Random variances and independent jumps both reduce, sometimes strongly, the correlation actually observed on returns; "Stocks jump together" puts part of it back.
SABR is absent (one maturity at a time, no path), and so is GARCH (fitted on past returns, not on option prices).

TWO WAYS TO ESTIMATE MERTON
"Smile & calibration" reads the parameters in option prices: what the market fears for the future, risk premium included.
"Merton on past returns" estimates them by maximum likelihood on daily returns: what actually happened. It does not need options. The dashed curve "Merton (returns)" of the smile tab shows the smile that history alone would justify.
Days are treated as independent, so a turbulent period can be read as a series of jumps. Heston and Bates are only calibrated on options: their variance is hidden in the returns and would need a filter.

GARCH
Estimated on past returns only (GJR-GARCH with Student-t shocks). On average the implied volatility is above the volatility realized afterwards (variance risk premium), but a GARCH forecast can be higher just after a shock.
"""


def analyse_options(chain: pd.DataFrame) -> dict:
    """Smile and calibrations; runs in the worker thread."""
    smiles = build_smiles(chain)
    quotes = thin_smiles(smiles)
    out = {"ticker": chain["ticker"].iloc[0], "quote_time": chain["quote_time"].iloc[0],
           "spot": float(chain["spot"].iloc[0]), "smiles": smiles, "atm": atm_term_structure(smiles),
           "models": {}, "errors": {}, "sabr": {}}
    for name, model_class in MODELS.items():
        out["models"][name] = calibrate(model_class, quotes)
        out["errors"][name] = fit_errors(out["models"][name], quotes)
    sabr_errors, ssvi_errors = quotes.copy(), quotes.copy()
    out["ssvi"] = calibrate_ssvi(quotes, out["spot"]) if quotes["maturity"].nunique() > 1 else None
    for maturity, group in quotes.groupby("maturity"):
        fit = calibrate_sabr(group["forward"].iloc[0], group["strike"], maturity, group["iv"])
        out["sabr"][maturity] = fit
        sabr_errors.loc[group.index, "error"] = fit.implied_vol(group["strike"].to_numpy()) - group["iv"]
        if out["ssvi"] is not None:
            ssvi_errors.loc[group.index, "error"] = out["ssvi"].implied_vol_k(group["k"], maturity) - group["iv"]
    out["errors"]["SABR"] = sabr_errors
    if out["ssvi"] is not None:
        out["errors"]["SSVI"] = ssvi_errors
    return out


def analyse_returns(closes: pd.Series, years: int) -> dict:
    """GARCH and Merton estimated on the last ``years`` of daily returns."""
    returns = np.log(closes).diff().dropna()
    returns = returns[returns.index > returns.index[-1] - pd.DateOffset(years=years)]
    return {"returns": returns, "garch": fit_garch(returns), "merton": fit_merton(returns)}


def _rmse(errors):
    return 100.0 * float(np.sqrt(np.mean(errors**2)))


class VolatilityGUI:
    # Tab -> needs option quotes, needs past returns. "optional": used if available.
    NEEDS = {"smile": (True, "optional"), "lab": (True, False), "surface": (True, False),
             "merton": ("optional", True), "garch": ("optional", True)}

    def __init__(self, root):
        self.root, self.results, self.bars = root, {}, {}
        self._options, self._closes = {}, {}  # caches by ticker, used by the worker thread only
        self._executor = ThreadPoolExecutor(max_workers=1)
        root.title("Volatility Models — Smile, Surface & GARCH")
        root.geometry("1320x880")
        downloaded = sorted({p.name.split("_options_")[0] for p in DATA.glob("*_options_*.csv")} - set(TICKERS.values()))
        self.tickers = TICKERS | {ticker: ticker for ticker in downloaded}

        self.status = ttk.Label(root, text="")
        self.status.pack(side=tk.BOTTOM, anchor=tk.W, padx=14, pady=(0, 8))
        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill=tk.BOTH, expand=True, padx=10, pady=(8, 4))
        self._build_smile_tab()
        frame = self._tab("Model lab", "lab")
        self.lab = ModelLab(frame, self._chart)
        self.lab.pack(fill=tk.BOTH, expand=True)
        self.pricing = ModelPricing(self.tabs, self._run, self._chart, self._textbox, self._write)
        self.tabs.add(self.pricing, text="Pricing with the models")
        self.surface_figure, self.surface_canvas = self._chart(self._tab("Surface & local volatility", "surface"))
        frame = self._tab("Merton on past returns", "merton")
        self.merton_text = self._textbox(frame, 14)
        self.merton_figure, self.merton_canvas = self._chart(frame)
        frame = self._tab("GARCH", "garch")
        self.garch_text = self._textbox(frame, 7)
        self.garch_figure, self.garch_canvas = self._chart(frame)
        notes = self._textbox(self._tab("Notes"), 40, font=("Helvetica", 14))
        self._write(notes, NOTES)
        HelpBubbles(root)
        self._open_default()

    # -- widgets ------------------------------------------------------------
    def _tab(self, title, key=None):
        """New tab; with a ``key``, it gets its own choice of stock."""
        frame = ttk.Frame(self.tabs)
        self.tabs.add(frame, text=title)
        if key is not None:
            options, returns = self.NEEDS[key]
            self.bars[key] = StockBar(
                frame, self.tickers, lambda **how: self.load(key, **how), years=returns is True,
                snapshots=(lambda: self.open_snapshot(key)) if options is True else None)
            self.bars[key].pack(fill=tk.X, pady=6)
        return frame

    @staticmethod
    def _chart(parent):
        figure = Figure(figsize=(9, 5), dpi=100, layout="constrained")
        canvas = FigureCanvasTkAgg(figure, master=parent)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        return figure, canvas

    @staticmethod
    def _textbox(parent, height, font=("Menlo", 12)):
        box = tk.Text(parent, height=height, wrap=tk.WORD, state=tk.DISABLED, font=font, padx=8, pady=6)
        box.pack(fill=tk.X)
        return box

    @staticmethod
    def _write(box, content):
        box.config(state=tk.NORMAL)
        box.delete("1.0", tk.END)
        box.insert(tk.END, content)
        box.config(state=tk.DISABLED)

    def _build_smile_tab(self):
        frame = self._tab("Smile & calibration", "smile")
        controls = ttk.Frame(frame)
        controls.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(controls, text="Expiry").pack(side=tk.LEFT, padx=(4, 4))
        self.expiry = tk.StringVar()
        self.expiry_box = ttk.Combobox(controls, textvariable=self.expiry, state="readonly", width=24)
        self.expiry_box.pack(side=tk.LEFT, padx=(0, 14))
        self.expiry_box.bind("<<ComboboxSelected>>", lambda _event: self.draw_smile())
        self.visible = {}
        for name in [*COLORS, "Merton (returns)"]:
            self.visible[name] = tk.BooleanVar(value=name != "SSVI")
            ttk.Checkbutton(controls, text=name, variable=self.visible[name], command=self.draw_smile).pack(side=tk.LEFT, padx=4)
        self.smile_text = self._textbox(frame, 13)
        self.smile_figure, self.smile_canvas = self._chart(frame)

    # -- loading ------------------------------------------------------------
    def load(self, key, refresh=False, path=None):
        """Load the stock chosen in a tab, compute what the tab needs and draw it."""
        bar = self.bars[key]
        ticker, years = bar.ticker, bar.years
        message = f"Calibrating {path.name}…" if path else f"Loading {ticker} and computing…"
        self._run(lambda: self._collect(key, ticker, years, refresh, path), message, lambda r: self.show(key, r),
                  failed=lambda: self._restore(key))

    def open_snapshot(self, key):
        path = filedialog.askopenfilename(initialdir=DATA, filetypes=[("Option snapshots", "*_options_*.csv")])
        if path:
            self.load(key, path=Path(path))

    def _collect(self, key, ticker, years, refresh=False, path=None):
        """Runs in the worker thread. What a tab finds optional may be missing from the result."""
        options, returns = self.NEEDS[key]
        out = {"years": years, "warning": ""}
        try:
            if path is not None:
                out |= analyse_options(load_option_snapshot(path))
                ticker = out["ticker"]
            else:
                if refresh or ticker not in self._options:
                    self._options[ticker] = latest_quotes(ticker, analyse_options, refresh, DATA)
                result, warning = self._options[ticker]
                out |= result | {"warning": "Yahoo has no usable quotes now, older ones used" if warning else ""}
        except Exception:
            if options is True:
                raise
            out["warning"] = "no usable option quotes"
        out["ticker"] = ticker
        if returns:
            try:
                if refresh or ticker not in self._closes:
                    self._closes[ticker] = recent_closes(ticker, DATA)
                out |= analyse_returns(self._closes[ticker], years)
            except Exception:
                if returns is True:
                    raise
        return out

    def _open_default(self):
        """Fill every tab with the last local data, without any download."""
        snapshots = sorted(DATA.glob(f"{DEFAULT}_options_*.csv"))
        if not snapshots:
            self.status.config(text="Choose a stock in a tab to download its data.")
            return

        def work():
            closes = price_history(DEFAULT, False, DATA)
            result = {"years": 5, "warning": ""} | analyse_options(load_option_snapshot(snapshots[-1]))
            return result if closes is None else result | analyse_returns(closes, 5)

        def show(result):
            for key, (_, returns) in self.NEEDS.items():
                if returns is not True or "garch" in result:
                    self.show(key, result)

        self._run(work, f"Calibrating {snapshots[-1].name}…", show)

    def _run(self, work, message, done, failed=None):
        """Run ``work`` in the thread, then ``done(result)`` here, or ``failed()`` after an error."""
        self._enable(False)
        self.status.config(text=message)
        self._poll(self._executor.submit(work), done, failed)

    def _enable(self, enabled):
        for bar in self.bars.values():
            bar.enable(enabled)
        for button in (self.pricing.button, self.pricing.refresh):
            button.config(state=tk.NORMAL if enabled else tk.DISABLED)

    def _poll(self, future, done, failed):
        if not future.done():
            self.root.after(80, self._poll, future, done, failed)
            return
        self._enable(True)
        self.status.config(text="")
        try:
            result = future.result()
        except Exception as exc:
            if failed is not None:
                failed()
            messagebox.showerror("Volatility models", str(exc))
            return
        done(result)

    def _restore(self, key):
        """After an error, the list shows again the stock that is on screen."""
        if key in self.results:
            self.bars[key].display(self.results[key]["ticker"], self.results[key]["years"])
        else:
            self.bars[key].stock.set("")

    # -- display ------------------------------------------------------------
    def show(self, key, r):
        self.results[key] = r
        self.bars[key].display(r["ticker"], r["years"])
        parts = []
        if "quote_time" in r:
            parts = [f"spot {r['spot']:.2f}", f"quotes of {r['quote_time'][:16].replace('T', ' ')} (New York)"]
        self.bars[key].status.config(text="  |  ".join([*parts, r["warning"]] if r["warning"] else parts))
        if key == "smile":
            labels = [f"{row.expiry}  ({row.maturity * 365:.0f} days)" for row in r["atm"].itertuples()]
            self.expiry_box.config(values=labels)
            self.expiry_box.current(min(4, len(labels) - 1))
            self.draw_smile()
        elif key == "lab":
            self.lab.load(r)
        else:
            {"surface": self._draw_surface, "merton": self._draw_merton, "garch": self._draw_garch}[key]()

    def draw_smile(self):
        r = self.results.get("smile")
        if r is None:
            return
        row = r["atm"].iloc[self.expiry_box.current()]
        maturity = row["maturity"]
        lines = [f"{'Model':<15}{'RMSE all':>9}{'this exp.':>10}   Parameters"]
        for name, errors in r["errors"].items():
            here = errors.loc[errors["maturity"] == maturity, "error"]
            if name == "SABR":
                fit = r["sabr"][maturity]
                parameters = f"alpha={fit.alpha:.4g}  rho={fit.rho:.3f}  nu={fit.nu:.3f}  (beta=1, this expiry only)"
            elif name == "SSVI":
                parameters = f"rho={r['ssvi'].rho:.3f}  eta={r['ssvi'].eta:.3f}  gamma={r['ssvi'].gamma:.3f}"
            else:
                parameters = "  ".join(f"{k.replace('volatility', 'vol').replace('intensity', 'freq')}={v:.3g}"
                                       for k, v in r["models"][name].parameters().items())
            lines.append(f"{name:<15}{_rmse(errors['error']):>9.2f}{_rmse(here):>10.2f}   {parameters}")
        lines += ["", f"Forward {row['forward']:.2f}   ATM volatility {row['atm_vol']:.2%}   "
                      f"ATM skew {row['skew']:.2f} (vol per unit of ln K/F)   RMSE in volatility points"]
        self._write(self.smile_text, "\n".join(lines))

        self.smile_figure.clear()
        ax, term = self.smile_figure.subplots(1, 2, width_ratios=[2, 1])
        market = r["smiles"][r["smiles"]["maturity"] == maturity]
        ax.errorbar(market["strike"], 100 * market["iv"], yerr=50 * market["iv_spread"], fmt="o", ms=3, color="black",
                    ecolor="lightgray", label="Market (bid-ask)", zorder=1)
        k = np.linspace(market["k"].min(), market["k"].max(), 150)
        strikes = row["forward"] * np.exp(k)
        for name in r["errors"]:
            if not self.visible[name].get():
                continue
            if name == "SABR":
                vol = r["sabr"][maturity].implied_vol(strikes)
            elif name == "SSVI":
                vol = r["ssvi"].implied_vol_k(k, maturity)
            else:
                vol = r["models"][name].implied_vol(k, maturity)
            ax.plot(strikes, 100 * vol, color=COLORS[name], lw=1.8, label=name)
        if "merton" in r and self.visible["Merton (returns)"].get():
            ax.plot(strikes, 100 * r["merton"].model.implied_vol(k, maturity), color="saddlebrown", ls="--", lw=1.8,
                    label="Merton (past returns)")
        ax.axvline(row["forward"], color="gray", ls=":", lw=1)
        ax.set(title=f"Smile {row['expiry']}", xlabel="Strike", ylabel="Implied volatility (%)")
        ax.legend(fontsize=9)
        term.plot(r["atm"]["maturity"], 100 * r["atm"]["atm_vol"], "o-", label="ATM-forward volatility")
        term.axvline(maturity, color="gray", ls=":", lw=1)
        term.set(title="Term structure", xlabel="Maturity (years)", ylabel="%")
        for axis in (ax, term):
            axis.grid(alpha=0.3)
        self.smile_canvas.draw_idle()

    def _draw_surface(self):
        self.surface_figure.clear()
        surface = self.results["surface"]["ssvi"]
        if surface is not None:
            t = np.linspace(max(surface.maturities[0], 0.04), surface.maturities[-1], 45)
            k = np.linspace(-0.35, 0.2, 60)
            levels = [("Implied volatility (SSVI)", surface.implied_vol_k), ("Local volatility (Dupire)", surface.local_vol_k)]
            for i, (title, function) in enumerate(levels, start=1):
                ax = self.surface_figure.add_subplot(1, 2, i, projection="3d")
                ax.plot_surface(*np.meshgrid(k, t), 100 * np.array([function(k, x) for x in t]), cmap="viridis", linewidth=0)
                ax.set(title=title, xlabel="ln(K/F)" if i == 1 else "ln(S/F)", ylabel="Years", zlabel="%")
                ax.view_init(25, -55)
        self.surface_canvas.draw_idle()

    def _draw_merton(self):
        r = self.results["merton"]
        self.merton_figure.clear()
        fit, returns = r["merton"], r["returns"]
        x, n = returns.to_numpy(), len(returns)
        volatility, garch = x.std() * np.sqrt(252), r["garch"]
        probability = fit.jump_probability(x)
        implied = r.get("models", {}).get("Merton")
        rows = [("Diffusion volatility", "volatility", "{:.1%}"), ("Jumps per year", "jump_intensity", "{:.2f}"),
                ("Average log-jump", "jump_mean", "{:+.1%}"), ("Jump std deviation", "jump_volatility", "{:.1%}")]
        lines = [f"{r['ticker']}: {n} daily returns, {returns.index[0]:%Y-%m-%d} to {returns.index[-1]:%Y-%m-%d}", "",
                 f"{'Merton':<24}{'past returns':>14}{'options':>12}"]
        for label, key, pattern in rows:
            option_value = "-" if implied is None else pattern.format(getattr(implied, key))
            lines.append(f"{label:<24}{pattern.format(getattr(fit.model, key)):>14}{option_value:>12}")
        total = "-" if implied is None else f"{np.sqrt(implied.mean_variance(1.0)):.1%}"
        # The GARCH likelihood is computed on returns in percent: convert the units.
        garch_likelihood = garch.log_likelihood + n * np.log(100.0)
        lines += [f"{'Total volatility':<24}{fit.total_volatility:>14.1%}{total:>12}", "",
                  f"Jumps explain {fit.jump_variance_share:.0%} of the variance of past returns.",
                  f"BIC (lower is better):  Black-Scholes {bic(normal_log_likelihood(x), 2, n):.0f}   "
                  f"Merton {bic(fit.log_likelihood, fit.n_parameters, n):.0f}   "
                  f"GARCH {bic(garch_likelihood, garch.n_parameters, n):.0f}"]
        self._write(self.merton_text, "\n".join(lines))

        ax, history = self.merton_figure.subplots(1, 2, width_ratios=[1, 1.4])
        counts, edges = np.histogram(x, bins=80, density=True)
        centers = 0.5 * (edges[1:] + edges[:-1])
        ax.semilogy(100 * centers[counts > 0], counts[counts > 0], "o", ms=3, color="black", label="Observed")
        grid = np.linspace(edges[0], edges[-1], 400)
        normal = np.exp(-0.5 * ((grid - x.mean()) / x.std()) ** 2) / (x.std() * np.sqrt(2 * np.pi))
        ax.semilogy(100 * grid, normal, color="tab:gray", label=f"Black-Scholes ({volatility:.0%})")
        ax.semilogy(100 * grid, np.exp(fit.log_density(grid)), color="tab:orange", lw=2, label="Merton")
        ax.set_ylim(0.3 * counts[counts > 0].min(), 3 * counts.max())
        ax.set(title="Distribution of daily returns (log scale)", xlabel="Daily return (%)")
        ax.legend(fontsize=9)
        jump = probability > 0.5
        history.plot(returns.index, 100 * x, lw=0.6, color="tab:blue")
        history.plot(returns.index[jump], 100 * x[jump], "o", ms=4, color="tab:red", label=f"Probable jump ({jump.sum()} days)")
        history.set(title="Daily returns (%)")
        history.legend(fontsize=9)
        for axis in (ax, history):
            axis.grid(alpha=0.3)
        self.merton_canvas.draw_idle()

    def _draw_garch(self):
        r = self.results["garch"]
        self.garch_figure.clear()
        fit, returns = r["garch"], r["returns"]
        self._write(self.garch_text, "\n".join([
            f"GJR-GARCH(1,1), Student-t   |   {fit.n_observations} daily returns, last one {returns.index[-1]:%Y-%m-%d}",
            f"alpha={fit.alpha:.3f}  gamma={fit.gamma:.3f} (extra effect of falls)  beta={fit.beta:.3f}  degrees of freedom={fit.nu:.1f}",
            f"persistence={fit.persistence:.3f}  half-life={fit.half_life:.0f} days  long-run volatility={fit.long_run_volatility:.1%}",
            f"Volatility forecast:  1 day {fit.forecast(1)[-1]:.1%}   1 month {fit.forecast(21)[-1]:.1%}   1 year {fit.forecast(252)[-1]:.1%}"]))
        ax, term = self.garch_figure.subplots(1, 2, width_ratios=[2, 1])
        ax.plot(returns.index, 100 * fit.volatility, lw=0.9)
        ax.set(title="Conditional volatility (annualized, %)")
        horizon = np.arange(1, 505)
        term.plot(horizon / 252, 100 * fit.forecast(504), label="GARCH forecast")
        if "atm" in r:
            atm = r["atm"][r["atm"]["maturity"] <= 2]
            term.plot(atm["maturity"], 100 * atm["atm_vol"], "o-", ms=4, label="ATM implied")
        term.set(title="Forecast vs implied", xlabel="Horizon (years)", ylabel="%")
        term.legend(fontsize=9)
        for axis in (ax, term):
            axis.grid(alpha=0.3)
        self.garch_canvas.draw_idle()


def main():
    root = tk.Tk()
    VolatilityGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
