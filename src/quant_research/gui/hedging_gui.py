"""Hedging GUI: delta hedging of vanilla options and autocallables, with explained P&L."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import numpy as np
import pandas as pd
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter

from quant_research.data.loaders.stock_market import US_LARGE_CAPS, price_history
from quant_research.gui.structured_products_gui import PROTECTIONS, _ProductTab
from quant_research.portfolio.note_hedging import hedge_note
from quant_research.portfolio.option_hedging import (
    STRATEGIES, hedge_book, realized_volatility, rolling_hedge, simulate_spots,
)
from quant_research.pricing.autocallable_models import athena

SIMULATED = "Simulated"
HISTORY = {"S&P 500 (SPY, VIX)": "SPY", **{f"{name} ({ticker})": ticker for ticker, name in US_LARGE_CAPS.items()}}
POSITIONS = {"Buy": 1.0, "Sell": -1.0}
DAYS = 252  # trading days per year
GROUPS = {"Delta (hedged)": ("delta",), "Gamma": ("gamma",), "Theta + carry": ("theta", "carry"), "Vega": ("vega",),
          "Vanna + volga": ("vanna", "volga"), "Costs": ("costs",), "Unexplained": ("unexplained",)}
COLORS = dict(zip(GROUPS, ("tab:blue", "tab:green", "tab:red", "tab:purple", "tab:orange", "tab:brown", "tab:gray")))

NOTES = """WHAT IS SIMULATED

One book of options of a single maturity, valued every day at its implied volatility, hedged with shares and financed at the risk-free rate. It starts from zero wealth, so its final wealth is the P&L. Amounts are for 100 of underlying at inception: 1.00 is 1% of the initial spot.

EXPLAINED P&L

Each day: delta, gamma, vega, theta, vanna, volga, carry (interest and dividends), costs, and what is left unexplained. The pieces always add up to the total. With a hedge every day the delta line is zero by construction: each day, the shares lose exactly what the delta of the options earns, or the opposite. "Delta detail" gives the two amounts. What remains is gamma against theta, and vega if the implied volatility moves. Hedge less often ("Every ... days", "Delta band") and the delta line is no longer zero.
Buying a hedged option is a bet that the underlying will move more than its implied volatility says. Selling it is the opposite.
The unexplained part grows with large moves and close to expiry, where the Greeks change within the day.

HISTORICAL DATA

Yahoo gives past prices of stocks, not of options. The implied volatility of the past is therefore a proxy, not a quote:
S&P 500: the VIX times a multiplier. The VIX includes the skew and is above the at-the-money volatility: on 11 December 2026 the 28-day at-the-money volatility of SPY was about 85% of it, hence the default.
Stocks: the volatility realized over the previous 21 days times the multiplier. Results on stocks show how hedging works, not what selling options earned.
Closing prices are adjusted for dividends, so no dividend yield is added. The options are European.

BACKTEST

The same strategy, at the money, is opened again every 21 trading days and held to expiry. P&L in % of the spot at each inception, without margin or liquidity constraints.

AUTOCALL

The bank sells an Athena at its model value and hedges the delta every day with one constant volatility. The path may realize another volatility.
Near the protection barrier at maturity, the repayment jumps. The delta can reach several times the notional, and the hedge becomes impossible to follow.
Barrier shift: the bank charges and hedges a note whose barrier is a little lower, which never pays less than the real one. The client pays for this reserve.
Maximum hedge: a limit on the shares held, in multiples of the notional.
"""


def _legs(strategy, strike, width, sign):
    return tuple((sign * q, kind, k) for q, kind, k in STRATEGIES[strategy](strike, width))


def market_history(ticker, multiplier, refresh=False):
    """Past closes and proxy of the implied volatility, in decimals."""
    def closes(name):
        data = None if refresh else price_history(name, allow_download=False)
        return price_history(name, allow_download=True) if data is None else data

    spot = closes(ticker)
    if ticker == "SPY":
        implied = closes("^VIX") / 100
    else:
        returns = np.log(spot).diff()
        implied = np.sqrt(DAYS * (returns**2).rolling(21).mean())
    return pd.DataFrame({"spot": spot, "implied": multiplier * implied}).dropna()


def _date_axis(ax):
    locator = AutoDateLocator(maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))


class _HedgeTab(_ProductTab):
    def _summary(self, parts):
        total = sum(parts.values())
        lines = [f"{name:<16}{sum(parts[c] for c in group):>10.3f}" for name, group in GROUPS.items()]
        return lines + [f"{'TOTAL':<16}{total:>10.3f}"]


class VanillaTab(_HedgeTab):
    first_chart, second_chart = "Path and hedge", "Explained P&L"

    def __init__(self, parent):
        super().__init__(parent)
        self.result_text.config(height=15)
        self.spread_figure, self.spread_canvas = self._chart("How often to hedge?")
        self._history = {}  # cache, used by the worker thread only
        self.seed = 1
        boxes = self._choices("Position", [("Strategy", "strategy", tuple(STRATEGIES)), ("Side", "side", tuple(POSITIONS)),
                                           ("Underlying", "source", (SIMULATED, *HISTORY))])
        boxes["source"].bind("<<ComboboxSelected>>", lambda _event: self._refresh_groups())
        self.position_group = boxes["source"].master
        self.simulation_group = self._group("Simulation", [("Implied volatility", "implied", "0.20"),
                                                           ("Realized volatility", "realized", "0.25"), ("Drift", "drift", "0.05")])
        self.history_group = self._group("History", [("Start (YYYY-MM-DD)", "start", "2020-02-20"),
                                                     ("Multiplier of the proxy", "multiplier", "0.85")])
        self._group("Contract", [("Trading days to expiry", "days", "63"), ("Strike (% of spot)", "strike", "100"),
                                 ("Width of spreads (%)", "width", "10"), ("Risk-free rate", "rate", "0.03")])
        self._group("Hedge", [("Every ... days", "every", "1"), ("Delta band", "band", "0"), ("Costs (bps)", "cost", "1")])
        self._action()
        ttk.Button(self.status.master, text="New random path", command=self._new_path).pack(side=tk.RIGHT)
        self.vars["strategy"].set("Straddle")
        self._refresh_groups()

    def _refresh_groups(self):
        simulated = self.vars["source"].get() == SIMULATED
        self.simulation_group.pack_forget()
        self.history_group.pack_forget()
        (self.simulation_group if simulated else self.history_group).pack(fill=tk.X, pady=(0, 2), after=self.position_group)

    def _new_path(self):
        self.seed += 1
        self.calculate()

    def read(self):
        source = self.vars["source"].get()
        out = self._numbers("days", "strike", "width", "rate", "every", "band", "cost")
        for key in ("days", "every"):
            if out[key] < 1 or out[key] != int(out[key]):
                raise ValueError(f"{key} must be a whole number, 1 or more.")
            out[key] = int(out[key])
        if not 2 <= out["days"] <= 1260 or out["strike"] <= 0 or not 0 < out["width"] < out["strike"]:
            raise ValueError("Use 2 to 1260 days, a positive strike and a width smaller than the strike.")
        out |= {"ticker": HISTORY.get(source), "strategy": self.vars["strategy"].get(), "side": self.vars["side"].get(),
                "seed": self.seed}
        if out["ticker"]:
            out |= self._numbers("multiplier")
            if out["multiplier"] <= 0:
                raise ValueError("The multiplier must be positive.")
            try:
                out["start"] = pd.Timestamp(self.vars["start"].get())
            except ValueError:
                raise ValueError("The start date must look like 2020-02-20.") from None
        else:
            out |= self._numbers("implied", "realized", "drift")
            if min(out["implied"], out["realized"]) <= 0:
                raise ValueError("Volatilities must be positive.")
        return out

    def compute(self, p):
        maturity = p["days"] / DAYS
        legs = _legs(p["strategy"], p["strike"], p["width"], POSITIONS[p["side"]])
        hedge = dict(rate=p["rate"], band=p["band"], cost_bps=p["cost"])
        dates = None
        if p["ticker"]:
            key = (p["ticker"], p["multiplier"])
            if key not in self._history:
                self._history[key] = market_history(*key)
            window = self._history[key].loc[p["start"]:].iloc[:p["days"] + 1]
            if len(window) < p["days"] + 1:
                raise ValueError("Not enough history after the start date.")
            dates, times = window.index, np.arange(p["days"] + 1) / DAYS
            spots = 100 * window["spot"].to_numpy() / window["spot"].iloc[0]
            implied = window["implied"].to_numpy()
            level = realized = float(implied[0])  # simulations below: hedging error alone
        else:
            times, paths = simulate_spots(100, p["realized"], maturity, p["days"], drift=p["drift"], seed=p["seed"])
            spots, implied, level, realized = paths[:, 0], p["implied"], p["implied"], p["realized"]
        one = hedge_book(legs, maturity, times, spots, implied, every=p["every"], **hedge)
        # Same contract on many simulated paths, for several hedging frequencies.
        times, many = simulate_spots(100, realized, maturity, p["days"], 4000, drift=p.get("drift", 0.0), seed=99)
        spread = {}
        for label, every in (("Every day", 1), ("Every week", 5), ("Every month", 21), ("Once, at inception", p["days"])):
            if every < p["days"] or label.startswith("Once"):
                spread[label] = hedge_book(legs, maturity, times, many, level, every=every, **hedge).final
        return {"one": one, "dates": dates, "implied": implied, "realized": float(realized_volatility(spots, 1 / DAYS)),
                "spread": spread, "level": level, "simulated": realized}

    def show(self, p, r):
        one, dates = r["one"], r["dates"]
        parts = {k: float(v) for k, v in one.explained().items()}
        where = p["ticker"] or "simulated path"
        lines = [f"{p['side'].upper()} {p['strategy'].upper()}  {p['days']} trading days, {where}"
                 + (f" from {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}" if dates is not None else ""),
                 f"Option value at inception {one.values[0]:.3f} | implied volatility {r['level']:.1%} | realized on this path {r['realized']:.1%}",
                 "", *self._summary(parts)]
        shares = float(np.sum(one.shares * np.diff(one.spots)))
        lines += ["", f"Delta detail: options {parts['delta'] - shares:+.3f}, shares of the hedge {shares:+.3f}"]
        if p["ticker"]:
            lines += ["", "The past implied volatility is a proxy, not a quote (see Notes)."]
        self._write("\n".join(lines))

        x = np.arange(p["days"] + 1) if dates is None else dates
        self.greeks_figure.clear()
        top, middle, bottom = self.greeks_figure.subplots(3, 1, sharex=True, height_ratios=[2, 1, 1])
        top.plot(x, one.spots, color="black")
        for _, _, strike in _legs(p["strategy"], p["strike"], p["width"], 1):
            top.axhline(strike, color="gray", linestyle=":")
        top.set_title("Underlying (100 at inception), strikes dotted", fontsize=10)
        middle.step(x[:-1], one.shares, where="post")
        middle.set_title("Shares held", fontsize=10)
        bottom.plot(x, 100 * np.broadcast_to(r["implied"], len(x)), color="tab:purple")
        bottom.set_title("Implied volatility (%)", fontsize=10)
        self.payoff_figure.clear()
        ax = self.payoff_figure.add_subplot(111)
        for name, group in GROUPS.items():
            ax.plot(x[1:], np.cumsum(sum(one.components[c] for c in group)), color=COLORS[name], label=name, linewidth=1.4)
        ax.plot(x[1:], np.cumsum(one.total), color="black", linewidth=2.5, label="Total")
        ax.set(title="Cumulative P&L by source", ylabel="% of initial spot")
        ax.legend(fontsize=9)
        if dates is not None:
            _date_axis(bottom)
            _date_axis(ax)
        self.spread_figure.clear()
        axis = self.spread_figure.add_subplot(111)
        low = min(np.quantile(v, 0.005) for v in r["spread"].values())
        high = max(np.quantile(v, 0.995) for v in r["spread"].values())
        for name, final in r["spread"].items():
            axis.hist(np.clip(final, low, high), bins=80, range=(low, high), histtype="step", linewidth=1.8,
                      label=f"{name}: mean {final.mean():+.2f}, std {final.std():.2f}")
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set(title=f"Final P&L on 4,000 simulated paths: implied {r['level']:.1%}, realized {r['simulated']:.1%}", xlabel="% of initial spot")
        axis.legend(fontsize=9)
        for a in (top, middle, bottom, ax, axis):
            a.grid(alpha=0.3)
        for canvas in (self.greeks_canvas, self.payoff_canvas, self.spread_canvas):
            canvas.draw_idle()


class BacktestTab(_HedgeTab):
    first_chart, second_chart = "P&L of each trade", "Implied against realized"

    def __init__(self, parent):
        super().__init__(parent)
        self._history = {}
        self._choices("Strategy", [("Underlying", "source", tuple(HISTORY)), ("Strategy", "strategy", tuple(STRATEGIES)),
                                   ("Side", "side", tuple(POSITIONS))])
        self.vars["strategy"].set("Straddle")
        self.vars["side"].set("Sell")
        self._group("Rules", [("Trading days per trade", "days", "21"), ("Width of spreads (%)", "width", "5"),
                              ("Multiplier of the proxy", "multiplier", "0.85"), ("Hedge every ... days", "every", "1"),
                              ("Costs (bps)", "cost", "1"), ("Risk-free rate", "rate", "0.03")])
        self._action()
        self._refresh = False
        ttk.Button(self.status.master, text="Refresh prices", command=self._refresh_prices).pack(side=tk.RIGHT)

    def _refresh_prices(self):
        self._refresh = True
        self.calculate()

    def read(self):
        p = self._numbers("days", "width", "multiplier", "every", "cost", "rate")
        if any(p[k] < 1 or p[k] != int(p[k]) for k in ("days", "every")) or p["days"] < 2:
            raise ValueError("Days must be whole numbers; a trade lasts at least 2 days.")
        if p["multiplier"] <= 0 or not 0 < p["width"] < 100:
            raise ValueError("The multiplier must be positive and the width between 0 and 100.")
        refresh, self._refresh = self._refresh, False
        return p | {"ticker": HISTORY[self.vars["source"].get()], "strategy": self.vars["strategy"].get(),
                    "side": self.vars["side"].get(), "refresh": refresh}

    def compute(self, p):
        key = (p["ticker"], p["multiplier"])
        if p["refresh"] or key not in self._history:
            self._history[key] = market_history(*key, refresh=p["refresh"])
        data = self._history[key]
        return rolling_hedge(data["spot"], data["implied"], p["strategy"], int(p["days"]), p["width"] / 100,
                             POSITIONS[p["side"]], p["rate"], int(p["every"]), p["cost"])

    def show(self, p, trades):
        total = trades["total"]
        worst = trades.loc[total.idxmin()]
        average = {k: trades[k].mean() for group in GROUPS.values() for k in group}
        lines = [f"{p['side'].upper()} {p['strategy'].upper()} ON {p['ticker']}   {len(trades)} trades, "
                 f"{trades['start'].iloc[0]:%Y-%m-%d} to {trades['end'].iloc[-1]:%Y-%m-%d}",
                 f"Per trade: mean {total.mean():+.3f} | std {total.std():.3f} | winners {(total > 0).mean():.0%} | "
                 f"worst {worst['total']:+.2f} ({worst['start']:%Y-%m-%d})", "", "Average P&L per trade (% of spot)",
                 *self._summary(average)]
        self._write("\n".join(lines))
        self.greeks_figure.clear()
        top, bottom = self.greeks_figure.subplots(2, 1, sharex=True)
        top.bar(trades["end"], total, width=20, color=np.where(total > 0, "tab:green", "tab:red"))
        top.set_title("P&L of each trade (% of spot)", fontsize=10)
        bottom.plot(trades["end"], total.cumsum(), color="black")
        bottom.set_title("Cumulative P&L (sum, not compounded)", fontsize=10)
        self.payoff_figure.clear()
        ax = self.payoff_figure.add_subplot(111)
        points = ax.scatter(100 * (trades["implied"] - trades["realized"]), total, c=100 * trades["implied"], cmap="viridis", s=25)
        self.payoff_figure.colorbar(points, label="Implied volatility at inception (%)")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set(xlabel="Implied minus realized volatility (points)", ylabel="P&L (% of spot)", title="One point per trade")
        for a in (top, bottom, ax):
            a.grid(alpha=0.3)
        self.greeks_canvas.draw_idle()
        self.payoff_canvas.draw_idle()


AUTOCALL_PARAMETERS = (
    ("Volatility used to hedge", "What the bank expects. \"Realized volatility\" is what the stock then does."),
    ("Barrier shift (points)", "The bank charges and hedges as if the barrier were lower: with a barrier of 80, a shift of 3 means 77. "
                               "Losses near the barrier shrink, but the client pays a higher price."),
    ("Maximum hedge (x notional)", "The most shares the bank may hold: 2 is twice the notional. Used alone, it can make the worst "
                                   "losses larger."),
    ("Costs (bps)", "Paid on each purchase or sale of shares. 1 bp is 0.01%: with 2 bps, trading 100,000 costs 20."),
    ("Path shown: rank (%)", "Only chooses the path drawn below: 0 is the worst P&L, 50 the median, 100 the best."),
)


class AutocallTab(_HedgeTab):
    first_chart, second_chart = "One path", "All paths"
    PATHS = 2000

    def __init__(self, parent):
        super().__init__(parent)
        self.seed = 1
        self._choices("Barrier", [("Barrier observed", "monitoring", tuple(PROTECTIONS))])
        self._group("Athena (levels in % of initial)", [
            ("Maturity (years)", "maturity", "1"), ("Observations per year", "frequency", "2"),
            ("Coupon (% per year)", "coupon", "10"), ("Protection barrier", "barrier", "80")])
        self._group("Market", [("Volatility used to hedge", "volatility", "0.25"), ("Realized volatility", "realized", "0.25"),
                               ("Drift", "drift", "0.03"), ("Risk-free rate", "rate", "0.03"), ("Dividend yield", "dividend", "0.01")])
        self._group("Hedge", [("Barrier shift (points)", "shift", "0"), ("Maximum hedge (x notional)", "limit", "10"),
                              ("Costs (bps)", "cost", "2"), ("Path shown: rank (%)", "rank", "0")])
        self._action()
        ttk.Button(self.status.master, text="New random paths", command=self._new_paths).pack(side=tk.RIGHT)
        self._explain(AUTOCALL_PARAMETERS)

    def _explain(self, parameters):
        """Box between the results and the charts: what the main inputs mean."""
        self.result_text.config(height=9)
        box = ttk.LabelFrame(self.charts.master, text="What the parameters mean")
        box.pack(fill=tk.X, pady=(6, 0), before=self.charts)
        box.columnconfigure(1, weight=1)
        texts = []
        for row, (name, meaning) in enumerate(parameters):
            ttk.Label(box, text=name, font=("Helvetica", 12, "bold")).grid(row=row, column=0, sticky=tk.NW, padx=(8, 12), pady=1)
            texts.append(ttk.Label(box, text=meaning, font=("Helvetica", 12), justify=tk.LEFT))
            texts[-1].grid(row=row, column=1, sticky=tk.W, pady=1)
        box.bind("<Configure>", lambda event: [text.config(wraplength=max(event.width - 250, 200)) for text in texts])

    def _new_paths(self):
        self.seed += 1
        self.calculate()

    def read(self):
        p = self._numbers("maturity", "frequency", "coupon", "barrier", "volatility", "realized", "drift", "rate",
                          "dividend", "shift", "limit", "cost", "rank")
        if p["frequency"] < 1 or p["frequency"] != int(p["frequency"]) or DAYS % int(p["frequency"]):
            raise ValueError("Observations per year must divide 252: 1, 2, 3, 4, 6 or 12.")
        if p["maturity"] > 5 or min(p["volatility"], p["realized"]) <= 0 or p["limit"] < 0 or p["cost"] < 0:
            raise ValueError("Use at most 5 years, positive volatilities, and non-negative limit and costs.")
        if not 0 <= p["rank"] <= 100 or not 0 <= p["shift"] < p["barrier"]:
            raise ValueError("The rank lies between 0 and 100, the barrier shift between 0 and the barrier.")
        terms = dict(coupon=p["coupon"] / 100, frequency=int(p["frequency"]), first_call=1 / p["frequency"],
                     monitoring=PROTECTIONS[self.vars["monitoring"].get()])
        p["note"] = athena(p["maturity"], barrier=p["barrier"] / 100, **terms)
        p["model"] = athena(p["maturity"], barrier=(p["barrier"] - p["shift"]) / 100, **terms)
        return p | {"seed": self.seed}

    def compute(self, p):
        steps = round(p["maturity"] * DAYS)
        times, spots = simulate_spots(1.0, p["realized"], p["maturity"], steps, self.PATHS, p["drift"], p["seed"])
        # Long notes: hedge the same days with a coarser grid, to keep the wait short.
        return hedge_note(p["note"], times, spots, p["rate"], p["volatility"], p["dividend"], p["model"], p["limit"],
                          p["cost"], space_steps=400, steps_per_year=50)

    def show(self, p, r):
        final = 100 * r.final
        order = np.argsort(final)
        path = order[min(int(p["rank"] / 100 * len(order)), len(order) - 1)]
        last = int(r.end[path])
        note, level = p["note"], 100 * r.spots[last, path]
        called = r.called.mean()
        loss = ~r.called & (r.spots[-1] < note.protection_barrier) if note.monitoring == "maturity" else None
        lines = [f"SOLD ATHENA   T={p['maturity']:g}y  coupon={p['coupon']:g}%  barrier={p['barrier']:g}%"
                 + (f", hedged at {p['barrier'] - p['shift']:g}%" if p["shift"] else ""),
                 f"Price received {100 * r.values[0, 0]:.3f} % of notional", "",
                 f"P&L of the bank on {len(final)} paths, in % of notional",
                 f"mean {final.mean():+.3f} | std {final.std():.3f} | 1% worst below {np.quantile(final, 0.01):+.2f} | worst {final.min():+.2f}",
                 f"Called before or at maturity: {called:.0%}" + ("" if loss is None else f" | ends below the barrier: {loss.mean():.0%}"),
                 "", f"Path shown: P&L {final[path]:+.3f}, "
                     f"{'called' if r.called[path] else 'not called'} at {r.times[last]:.2f}y, underlying at {level:.1f}%",
                 f"Largest hedge on this path: {np.abs(r.shares[:, path]).max():.2f} x notional"]
        self._write("\n".join(lines))
        self.greeks_figure.clear()
        axes = self.greeks_figure.subplots(3, 1, sharex=True, height_ratios=[2, 1, 1])
        t = r.times[:last + 1]
        axes[0].plot(t, 100 * r.spots[:last + 1, path], color="black")
        axes[0].axhline(100, color="tab:green", linestyle="--")
        axes[0].axhline(100 * note.protection_barrier, color="tab:red", linestyle="--")
        for date in note.times:
            axes[0].axvline(date, color="gray", linestyle=":", linewidth=1)
        axes[0].set_title("Underlying; trigger (green), barrier (red), observation dates (dotted)", fontsize=10)
        axes[1].step(t, r.shares[:last + 1, path], where="post")
        axes[1].set_title("Hedge (x notional)", fontsize=10)
        axes[2].plot(t, 100 * r.wealth[:last + 1, path], color="tab:blue")
        axes[2].axhline(0, color="black", linewidth=0.8)
        axes[2].set_title("Cumulative P&L of the bank (% of notional)", fontsize=10)
        self.payoff_figure.clear()
        left, right = self.payoff_figure.subplots(1, 2)
        left.hist(np.clip(final, *np.quantile(final, [0.002, 0.998])), bins=70, color="tab:blue")
        left.axvline(0, color="black", linewidth=0.8)
        left.set(title="Final P&L (% of notional)")
        ended = r.end == len(r.times) - 1
        right.scatter(100 * r.spots[-1][ended], final[ended], s=6)
        right.axvline(100 * note.protection_barrier, color="tab:red", linestyle="--")
        right.axvline(100, color="tab:green", linestyle="--")
        right.set(title="Notes alive until maturity", xlabel="Final level (%)", ylabel="P&L")
        for ax in (*axes, left, right):
            ax.grid(alpha=0.3)
        self.greeks_canvas.draw_idle()
        self.payoff_canvas.draw_idle()


class HedgingGUI:
    def __init__(self, root):
        self.root = root
        root.title("Hedging & P&L")
        root.geometry("1320x900")
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        self.vanilla, self.backtest, self.autocall = (tab(self.notebook) for tab in (VanillaTab, BacktestTab, AutocallTab))
        notes = ttk.Frame(self.notebook)
        text = tk.Text(notes, wrap=tk.WORD, font=("Helvetica", 14), padx=20, pady=15)
        text.insert("1.0", NOTES)
        text.config(state=tk.DISABLED)
        text.pack(fill=tk.BOTH, expand=True)
        for frame, title in ((self.vanilla, "Vanilla options"), (self.backtest, "Backtest"),
                             (self.autocall, "Autocall"), (notes, "Notes")):
            self.notebook.add(frame, text=title)
        self.vanilla.calculate()
        self.autocall.calculate()


def main():
    root = tk.Tk()
    HedgingGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
