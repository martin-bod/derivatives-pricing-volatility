"""Help bubbles: keep the pointer on the name of a parameter to read what it means."""

import tkinter as tk

DELAY = 2000  # milliseconds

_CALIBRATION = "Tick to show this model on the chart, or to include it in the prices."

# Name shown on the screen -> meaning. Lower and upper case are equivalent.
PARAMETERS = {
    # Market
    "Spot": "Price of the underlying today.",
    "Spot Price": "Price of the underlying today.",
    "Spot (% of initial)": "Price today compared with the first fixing of the note: 100 on the day it is issued, 90 after a fall of 10%.",
    "Risk-free rate": "Interest rate without credit risk, per year and continuously compounded. 0.03 means 3%.",
    "Dividend yield": "Dividends paid by the underlying, as a yearly rate. 0.01 means 1%. Higher dividends lower calls and raise puts.",
    "Volatility": "Size of the moves of the underlying, per year. 0.20 means 20%. Higher volatility makes calls and puts more expensive.",
    "Volatility (ATM)": "Yearly volatility used for a strike close to the current price (at the money). 0.20 means 20%.",
    "Skew (dσ/dlnK)": "Slope of the volatility smile. Negative: low strikes have a higher volatility, as on equity markets.",
    "Skew (dσ/dlnK), 0 = flat": "Slope of the volatility smile. Negative: low strikes have a higher volatility, as on equity markets. 0 is plain Black-Scholes.",
    "Stock": "Underlying of the calculation. Choosing a stock loads its Yahoo Finance data.",
    "Stock 1": "First stock of the basket. Its options give its volatility.",
    "Stock 2": "Second stock of the basket. The product follows the worst or the best performance of the basket.",
    "Stock 3": "Third stock of the basket, optional. One more stock makes a worst-of riskier.",
    "Underlying": "Simulated prices, or the real past prices of an index or a stock.",
    # Options
    "Strike": "Price at which the option can be exercised, in % of the first fixing.",
    "Strike K": "Price at which the option can be exercised.",
    "Strike Price": "Price at which the option can be exercised.",
    "Strike (% of initial)": "Price at which the option can be exercised: 100 is the price today.",
    "Strike (% of spot)": "Price at which the option can be exercised: 100 is the price at the start.",
    "Maturity (years)": "Time left until the product ends. 0.5 means six months.",
    "Option": "A call gains when the underlying rises, a put when it falls.",
    "Option Type": "A call gains when the underlying rises, a put when it falls.",
    "Exercise Style": "European: exercised at maturity only. American: exercised at any time, so it is worth at least as much.",
    "Expiry": "Date at which the options on the chart end.",
    # Barriers and digitals
    "Barrier type": "In: the option exists only if the barrier is touched. Out: it disappears when the barrier is touched. Up or down: side of the barrier.",
    "Barrier H": "Price level that creates or cancels the option when it is touched.",
    "Payoff": "Cash-or-nothing pays a fixed amount, asset-or-nothing pays the underlying, if the option ends in the money.",
    "Cash payout Q": "Fixed amount paid if the option ends in the money.",
    "Spread width": "Gap between the two strikes of the option spread that replicates the digital. Narrower is closer to the digital but harder to hedge.",
    # Notes
    "Product": "Product to price. Reverse convertible: fixed coupons. Athena: coupons paid when the note is called. Phoenix: coupons paid during its life.",
    "Basket": "Worst-of: the product follows the stock that performed worst. Best-of: the one that performed best.",
    "Barrier observed": "At maturity only: just the last price counts. Continuous: one touch during the life is enough, which is riskier for the client.",
    "Barrier watched continuously": "Ticked: one touch during the life is enough to lose the protection. Otherwise only the last price counts.",
    "Observations per year": "Number of dates per year when the note can pay a coupon or be called. 2 means every six months.",
    "Coupon (% per year)": "Interest paid to the client, in % of the notional per year.",
    "Protection barrier": "Below this level, the client loses the fall of the underlying. Above it, the capital is repaid in full. In % of the first fixing.",
    "Protection barrier (%)": "Below this level, the client loses the fall of the underlying. Above it, the capital is repaid in full. In % of the first fixing.",
    "Autocall trigger": "If the underlying is at or above this level on an observation date, the note is repaid early. In % of the first fixing.",
    "Step-down per year": "Points by which the autocall trigger falls each year. 5 makes an early repayment easier with time.",
    "First call (years)": "No early repayment before this date.",
    "Coupon barrier": "A Phoenix pays its coupon if the underlying is at or above this level. In % of the first fixing.",
    "Memory": "Ticked: the coupons missed earlier are paid as soon as the underlying is back above the coupon barrier.",
    "Issuer spread": "Extra rate that pays for the risk that the bank defaults. 0.01 means 1% per year. A higher spread lowers the value of the note.",
    "Seller margin (%)": "Margin kept by the seller. It is used to find the fair coupon: 2 means that the note is worth 98 at issue.",
    "Source": "Correlation measured on daily returns over one year, or entered by hand.",
    "Pairs 1-2, 1-3, 2-3": "Correlation between each pair of stocks, from -1 to 1. Close to 1, they move together.",
    "Correlation (blank = 1y history)": "Correlation between the stocks, from -1 to 1. Leave it empty to use the one measured over the past year.",
    # Convertible bonds
    "Face Value": "Amount repaid at maturity if the bond is not converted.",
    "Coupon Rate": "Interest paid by the bond, per year. 0.04 means 4% of the face value.",
    "Credit Spread": "Extra rate that pays for the risk that the issuer defaults. 0.02 means 2% per year. A higher spread lowers the bond.",
    "Conversion Ratio": "Number of shares received for one bond if it is converted.",
    "Coupon Frequency (per year)": "Number of coupons per year. 2 means every six months.",
    "Time To Next Coupon (blank=auto)": "Time until the next coupon, in years. Leave it empty for one full coupon period.",
    # Methods
    "Pricing Model": "Method used to compute the price. Black-Scholes is a formula; the others split time into steps or simulate paths.",
    "Volatility model": "How volatility behaves: constant (Black-Scholes), depending on the price (local), random (Heston), or with jumps (Merton).",
    "Method": "Formula, finite differences (PDE) or simulation (Monte Carlo). The methods available depend on the model.",
    "Steps (tree / PDE / MC time steps)": "Number of time steps. More steps are more precise and slower.",
    "Steps (tree / PDE grid)": "Number of time steps. More steps are more precise and slower.",
    "Max Steps": "Largest number of steps tested on the convergence chart.",
    "MC Paths (Monte Carlo only)": "Number of simulated paths. Four times more paths halve the error.",
    "Paths": "Number of simulated paths. Four times more paths halve the error.",
    "Time steps": "Number of dates on each simulated path.",
    # Volatility models
    "Model": "Model whose parameters you can move.",
    "Initial variance v0": "Variance today in the Heston model: volatility squared. 0.04 is a volatility of 20%. It sets the level of the short smiles.",
    "Mean reversion κ": "Speed at which the variance returns to its long-run level. Higher: the smile flattens faster with maturity.",
    "Long-run variance θ": "Level to which the variance returns. 0.04 is a volatility of 20%. It sets the level of the long smiles.",
    "Long-run volatility": "Level to which the volatility returns in the Heston model. 0.20 means 20%.",
    "Vol of variance ξ": "How random the variance is. Higher: a more curved smile.",
    "Vol of vol": "How random the variance is. Higher: a more curved smile.",
    "Spot/vol correlation ρ": "Link between the price and its volatility. Negative: volatility rises when the price falls, which tilts the smile.",
    "Spot/vol correlation": "Link between the price and its volatility. Negative: volatility rises when the price falls, which tilts the smile.",
    "Jumps per year": "Average number of sudden jumps per year.",
    "Average log-jump": "Average size of a jump. -0.10 is a fall of about 10%.",
    "Mean log-jump": "Average size of a jump. -0.08 is a fall of about 8%.",
    "Jump std deviation": "How much the size of the jumps varies.",
    "Jump volatility": "How much the size of the jumps varies.",
    "LSV mixing η": "Share of random volatility in the LSV model: 0 is pure local volatility, 1 keeps all the randomness of Heston.",
    "Stocks jump together (Merton, Bates)": "Ticked: a jump hits all the stocks at the same time. Otherwise each stock has its own jumps.",
    "Black-Scholes": "One constant volatility. The benchmark to beat. " + _CALIBRATION,
    "Local volatility": "Volatility that depends on price and time, and reproduces the market smiles. " + _CALIBRATION,
    "Merton": "Constant volatility plus sudden jumps. " + _CALIBRATION,
    "Heston": "Random volatility, linked to the price. " + _CALIBRATION,
    "Bates": "Heston plus jumps. " + _CALIBRATION,
    "LSV": "Local volatility mixed with random volatility. " + _CALIBRATION,
    "SABR": "Curve fitted on one maturity at a time. " + _CALIBRATION,
    "SSVI": "Surface fitted on all the maturities together. " + _CALIBRATION,
    "Merton (returns)": "Smile that the past returns alone would justify, with jumps estimated on history and not on options.",
    # Hedging
    "Strategy": "Options held. Straddle: call and put at the same strike. Strangle: at two strikes. Spread, risk reversal and butterfly combine several strikes.",
    "Side": "Buy: you gain if the underlying moves more than expected. Sell: you gain if it moves less (for a straddle hedged in delta).",
    "Implied volatility": "Volatility used to price the options and compute their delta. 0.20 means 20%.",
    "Realized volatility": "Volatility that the simulated price really has. The gap with the volatility used to price and hedge drives the P&L.",
    "Drift": "Average yearly growth of the simulated price. With a regular hedge it hardly changes the P&L.",
    "Start (YYYY-MM-DD)": "First day of the hedge, in the past.",
    "Multiplier of the proxy": "Yahoo has no past option prices: volatility is rebuilt from the VIX (SPY) or from past moves (stocks), times this number.",
    "Trading days to expiry": "Life of the options in trading days: 21 is one month, 63 three months, 252 one year.",
    "Trading days per trade": "Life of each trade in trading days. A new one starts when the previous one ends. 21 is one month.",
    "Width of spreads (%)": "Distance between the strikes of a strangle, a spread, a risk reversal or a butterfly. Not used for a call, a put or a straddle.",
    "Every ... days": "Number of trading days between two hedges. 1 is every day. Hedging less often costs less but leaves more risk.",
    "Hedge every ... days": "Number of trading days between two hedges. 1 is every day. Hedging less often costs less but leaves more risk.",
    "Delta band": "The hedge is changed only if the delta has moved by more than this. 0 changes it every time, 0.10 trades much less.",
    "Costs (bps)": "Paid on each purchase or sale of shares. 1 bp is 0.01%: with 2 bps, trading 100,000 costs 20.",
    "Volatility used to hedge": "Volatility expected by the bank: it sets the price of the note and the daily hedge. 0.25 means 25%.",
    "Barrier shift (points)": "The bank charges and hedges as if the barrier were lower: with a barrier of 80, a shift of 3 means 77. "
                              "Losses near the barrier shrink, but the client pays a higher price.",
    "Maximum hedge (x notional)": "The most shares the bank may hold: 2 is twice the notional. It limits the position, not the risk: "
                                  "used alone, it can make the worst losses larger.",
    "Path shown: rank (%)": "Only chooses the path drawn on the chart: 0 is the worst P&L, 50 the median, 100 the best.",
}
_MEANINGS = {name.lower(): meaning for name, meaning in PARAMETERS.items()}


def meaning(name):
    """Meaning of a name on the screen, or None. "Jumps per year: 0.5" is also understood."""
    name = str(name).lower()
    return _MEANINGS.get(name) or _MEANINGS.get(name.split(":")[0])


class HelpBubbles:
    """One bubble for a whole window; names created later are covered too."""

    def __init__(self, window, delay=DELAY):
        self.window, self.delay = window.winfo_toplevel(), delay
        self.bubble = self._pending = None
        for kind in ("TLabel", "TCheckbutton"):
            window.bind_class(kind, "<Enter>", self._enter, add="+")
            for event in ("<Leave>", "<ButtonPress>", "<Destroy>"):
                window.bind_class(kind, event, self.hide, add="+")

    def _enter(self, event):
        self.hide()
        widget = event.widget
        if widget.winfo_toplevel() is self.window and meaning(widget.cget("text")):
            self._pending = self.window.after(self.delay, self.show, widget)

    def show(self, widget):
        self._pending = None
        if not widget.winfo_exists():
            return
        self.bubble = tk.Toplevel(self.window)
        self.bubble.withdraw()
        self.bubble.overrideredirect(True)
        tk.Label(self.bubble, text=meaning(widget.cget("text")), wraplength=340, justify=tk.LEFT, padx=10, pady=7,
                 font=("Helvetica", 13), background="#fff8dc", foreground="black", borderwidth=1, relief=tk.SOLID).pack()
        self.bubble.update_idletasks()
        # Below the name, or above it when there is no room left on the screen.
        x = min(widget.winfo_rootx() + 12, widget.winfo_screenwidth() - self.bubble.winfo_reqwidth() - 10)
        y = widget.winfo_rooty() + widget.winfo_height() + 6
        if y + self.bubble.winfo_reqheight() > widget.winfo_screenheight() - 60:
            y = widget.winfo_rooty() - self.bubble.winfo_reqheight() - 6
        self.bubble.geometry(f"+{max(x, 0)}+{max(y, 0)}")
        self.bubble.deiconify()
        self.bubble.lift()

    def hide(self, _event=None):
        if self._pending is not None:
            self.window.after_cancel(self._pending)
            self._pending = None
        if self.bubble is not None:
            bubble, self.bubble = self.bubble, None
            bubble.destroy()
