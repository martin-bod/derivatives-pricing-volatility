# Derivatives Pricing & Volatility

[![Tests](https://github.com/martin-bod/derivatives-pricing-volatility/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/martin-bod/derivatives-pricing-volatility/actions/workflows/tests.yml)

Pricing, calibration, hedging and P&L explanation of equity derivatives in Python: reusable engines, desktop applications and step-by-step course notebooks (in French).

![Menu of the applications](docs/screenshots/menu.png)

## Quick Start

With Python 3.14 or later:

```bash
git clone https://github.com/martin-bod/derivatives-pricing-volatility.git
cd derivatives-pricing-volatility
python3.14 -m venv ~/venvs/quant_research
source ~/venvs/quant_research/bin/activate
pip install -r requirements.txt
pip install -e .
python run_gui_Menu.py
```

See the [installation guide](docs/INSTALLATION.md) for Windows, the macOS applications, market data and common problems.

## Contents

| Section | Covered |
|---|---|
| [01 Vanilla Options](01_Vanilla_Options) | Payoffs and strategies, Black-Scholes, Greeks (first and second order), implied volatility, binomial and trinomial trees, Monte Carlo, Crank-Nicolson PDE, model comparison |
| [02 Convertible Bonds](02_Convertible_Bonds) | Simple convertible: binomial, trinomial and PDE pricing, model comparison |
| [03 Structured Products](03_Structured_Products) | Barrier and digital options, reverse convertibles, Athena and Phoenix autocallables, worst-of and best-of on two or three stocks: closed forms, PDE, Monte Carlo, Greeks, replication. Notes can be priced on ten large US stocks with Yahoo Finance option quotes |
| [04 Volatility Models](04_Volatility_Models) | Implied volatility surface, GARCH, SABR, Merton, Heston, Bates, Dupire local volatility, local-stochastic volatility, correlated Monte Carlo on several stocks under each model |
| [05 Hedging and P&L](05_Hedging_and_PnL) | Delta hedging of options with costs, daily P&L explained by Greeks, straddle backtest on past prices, hedging an autocallable near its barrier; hedging and P&L engines for convertible bonds |

## Applications

The menu shows a preview of each application and opens it in its own window. In every application, keeping the pointer on the name of a parameter for two seconds shows what it means. Each one can also be started directly:

| Command | Application |
|---|---|
| `python run_gui_Menu.py` | Menu of all the applications |
| `python run_gui_Vanilla_Options.py` | Vanilla options |
| `python run_cb_gui.py` | Convertible bonds |
| `python run_gui_Structured_Products.py` | Barrier and digital options, reverse convertibles, autocallables, worst-of and best-of |
| `python run_gui_Volatility_Models.py` | Smile calibration, parameter lab, pricing with each model (one to three stocks), volatility surface, Merton on past returns, GARCH |
| `python run_gui_Hedging_PnL.py` | Delta hedging and P&L explanation of an option strategy, backtest on past prices, hedging of an autocallable |

The `.app` files are macOS shortcuts to the same commands. They expect the Python environment in `~/venvs/quant_research`.

| Structured products | Volatility models |
|---|---|
| ![Worst-of autocall](docs/screenshots/structured_worst_of.png) | ![Smile calibration](docs/screenshots/volatility_smile.png) |
| **Vanilla options** | **Hedging and P&L** |
| ![Vanilla options](docs/screenshots/vanilla_options.png) | ![Hedged straddle](docs/screenshots/hedging_option.png) |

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
│   └── gui/                  menu and desktop applications
├── tests/                    unit tests, with QuantLib cross-checks
├── docs/                     installation guide and screenshots
└── run_*.py                  application launchers
```

## Limits

This is an educational project. Prices rest on free, delayed Yahoo Finance quotes and simplified models; they are not trading prices or investment advice. Each course ends with its own list of limits.

## Licence

Code and courses are released under the [MIT licence](LICENSE). Market data is not included: it belongs to its providers and is downloaded from Yahoo Finance by the applications.
