# Derivatives Pricing & Volatility

Pricing, calibration, hedging and P&L explanation of equity derivatives in Python: reusable engines, desktop GUIs and step-by-step course notebooks (in French).

## Contents

| Section | Covered | In progress |
|---|---|---|
| [01 Vanilla Options](01_Vanilla_Options) | Payoffs and strategies, Black-Scholes, Greeks (first and second order), implied volatility, binomial and trinomial trees, Monte Carlo, Crank-Nicolson PDE, model comparison | – |
| [02 Convertible Bonds](02_Convertible_Bonds) | Simple convertible: binomial, trinomial and PDE pricing, model comparison | – |
| [03 Structured Products](03_Structured_Products) | Barrier and digital options, reverse convertibles, Athena and Phoenix autocallables, worst-of and best-of on two or three stocks: closed forms, PDE, Monte Carlo, Greeks, replication. Notes can be priced on ten large US stocks with Yahoo Finance option quotes | – |
| [04 Volatility Models](04_Volatility_Models) | Implied volatility surface, GARCH, SABR, Merton, Heston, Bates, Dupire local volatility, local-stochastic volatility, correlated Monte Carlo on several stocks under each model | – |
| [05 Hedging and P&L](05_Hedging_and_PnL) | Delta hedging of options with costs, daily P&L explained by Greeks, straddle backtest on real history, hedging an autocallable near its barrier; hedging and P&L engines for convertible bonds | – |

## Project Structure

```
├── 01_Vanilla_Options/       course notebooks
├── 02_Convertible_Bonds/
├── 03_Structured_Products/
├── 04_Volatility_Models/
├── 05_Hedging_and_PnL/
├── src/quant_research/       Python package
│   ├── pricing/              pricing engines
│   ├── models/volatility/    volatility models and calibration
│   ├── portfolio/            hedging and P&L attribution
│   ├── data/                 Yahoo Finance data
│   └── gui/                  desktop interfaces
├── tests/                    unit tests, with QuantLib cross-checks
└── run_*.py                  GUI launchers
```

## Graphical Interfaces

| Command | Interface |
|---|---|
| `python run_gui_Vanilla_Options.py` | Vanilla options |
| `python run_cb_gui.py` | Convertible bonds |
| `python run_gui_Structured_Products.py` | Barrier and digital options, reverse convertibles, autocallables, worst-of and best-of |
| `python run_gui_Volatility_Models.py` | Smile calibration, parameter lab, pricing with each model (one to three stocks), volatility surface, Merton on past returns, GARCH |
| `python run_gui_Hedging_PnL.py` | Delta hedging and P&L explanation of an option strategy, backtest on past prices, hedging of an autocallable |

The `.app` files are macOS shortcuts to the same commands. They expect a Python environment in `~/venvs/quant_research`.

## Environment

The project requires Python 3.14 or later and uses a dedicated virtual environment. Dependencies are listed in `requirements.txt`, and the package itself is installed with `pip install -e .`. Run the tests with `pytest`.

Market data files are not included in the repository. They can be downloaded from Yahoo Finance in the volatility GUI.

## Technology Stack

Python, NumPy, pandas, SciPy, statsmodels, Matplotlib, Tkinter, QuantLib (validation), yfinance, Jupyter.
