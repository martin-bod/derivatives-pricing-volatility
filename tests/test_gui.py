"""The menu and every application open and compute. Skipped without a display."""

import importlib
import time
import tkinter as tk
import tkinter.ttk

import numpy as np
import pandas as pd
import pytest

from quant_research.gui import menu_gui
from quant_research.gui.menu_gui import APPLICATIONS, ROOT, SCREENSHOTS, Application, MenuGUI, launch


@pytest.fixture
def root():
    try:
        window = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    window.withdraw()
    yield window
    window.destroy()


@pytest.fixture(autouse=True)
def errors(monkeypatch):
    """Message boxes would block the tests: record them instead."""
    shown = []
    monkeypatch.setattr("tkinter.messagebox.showerror", lambda *args, **kwargs: shown.append(args))
    return shown


def wait_until(root, condition, seconds=120):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timeout"
        root.update()
        time.sleep(0.02)


@pytest.mark.parametrize("application", APPLICATIONS, ids=lambda a: a.name)
def test_application_is_complete(application):
    assert importlib.util.find_spec(application.module)
    assert (ROOT / application.courses).is_dir()
    for _caption, file in application.views:
        assert (SCREENSHOTS / file).is_file(), file


def test_launch_runs_the_module_and_keeps_its_output():
    process = launch(Application("Version", "platform", "", "", ()))
    assert process.wait(timeout=60) == 0
    assert Application("Version", "platform", "", "", ()).log.read_text().strip()


def test_menu_opens_closes_and_reports_a_crash(root, errors, monkeypatch):
    root.deiconify()  # a hidden list sends no selection event
    menu = MenuGUI(root)
    root.update()
    menu.list.selection_set("4")
    wait_until(root, lambda: menu.title.cget("text") == "Hedging & P&L", 10)
    menu.turn(-1)
    assert menu.caption.cget("text").startswith("Autocall")

    class Process:
        returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

    process = Process()
    monkeypatch.setattr(menu_gui, "launch", lambda application: process)
    menu.open()
    assert menu.list.set("4", "status") == "open"
    menu.close()
    assert process.returncode == -15 and menu.list.set("4", "status") == "" and not errors

    crashed = Process()
    crashed.returncode = 1
    APPLICATIONS[4].log.write_text("ModuleNotFoundError: example")
    monkeypatch.setattr(menu_gui, "launch", lambda application: crashed)
    menu.open()
    wait_until(root, lambda: errors, 10)
    assert "ModuleNotFoundError: example" in errors[0][1] and not menu.processes


def test_option_and_convertible_applications(root, errors):
    from quant_research.gui.cb_pricing_gui import CBPricingGUI
    from quant_research.gui.option_pricing_gui import OptionPricingGUI

    for gui in (OptionPricingGUI, CBPricingGUI):
        window = tk.Toplevel(root)
        window.withdraw()
        app = gui(window)
        app.conv_params["steps"].set("60")
        app._calculate_single_price()
        app._calculate_greeks_tab()
        app._compare_models()
        app._analyze_convergence()
        root.update()
        assert "RESULTS" in app.results_text.get("1.0", tk.END)
    assert not errors


def test_structured_products_and_hedging_applications(root, errors):
    from quant_research.gui.hedging_gui import HedgingGUI
    from quant_research.gui.structured_products_gui import StructuredProductsGUI

    products = StructuredProductsGUI(tk.Toplevel(root))
    hedging = HedgingGUI(tk.Toplevel(root))
    tabs = [products.barrier_tab, products.digital_tab, products.note_tab, hedging.vanilla, hedging.autocall]
    wait_until(root, lambda: all(str(tab.button["state"]) != "disabled" for tab in tabs))
    assert all(len(tab.result_text.get("1.0", tk.END)) > 50 for tab in tabs)
    assert not errors


def test_each_volatility_tab_loads_its_own_stock(root, errors, monkeypatch, tmp_path):
    from test_stock_market import make_chain

    from quant_research.data.loaders import stock_market
    from quant_research.gui import volatility_gui

    def chain(ticker, **kwargs):
        if ticker == "TSLA":
            raise ValueError("no quotes")
        return make_chain(ticker=ticker)

    def history(ticker, *args):
        dates = pd.bdate_range("2021-12-01", periods=1300, name="Date", tz="America/New_York")
        returns = 0.01 * np.random.default_rng(len(ticker)).standard_t(5, 1300)
        return pd.DataFrame({"Close": 100 * np.exp(returns.cumsum())}, index=dates)

    monkeypatch.setattr(volatility_gui, "DATA", tmp_path)
    monkeypatch.setattr(stock_market, "download_option_chain", chain)
    monkeypatch.setattr(stock_market, "download_history", history)
    app = volatility_gui.VolatilityGUI(tk.Toplevel(root))
    root.update()
    assert "Choose a stock" in app.status.cget("text") and not app.results

    def choose(key, name):
        app.bars[key].stock.set(name)
        app.load(key)
        wait_until(root, lambda: str(app.pricing.button["state"]) != "disabled")

    for key, name in (("smile", "Apple (AAPL)"), ("lab", "Nvidia (NVDA)"), ("surface", "Apple (AAPL)"),
                      ("merton", "Meta (META)"), ("garch", "Tesla (TSLA)")):
        choose(key, name)
    assert not errors
    assert {k: r["ticker"] for k, r in app.results.items()} == {
        "smile": "AAPL", "lab": "NVDA", "surface": "AAPL", "merton": "META", "garch": "TSLA"}
    assert "no usable option quotes" in app.bars["garch"].status.cget("text")  # past returns are enough

    choose("smile", "Tesla (TSLA)")  # options are required here: the previous stock stays
    assert "TSLA" in errors.pop()[1] and not errors
    assert app.bars["smile"].stock.get() == "Apple (AAPL)" and app.results["smile"]["ticker"] == "AAPL"


def test_pricing_tab_chooses_its_first_stock(root, errors):
    from quant_research.gui.volatility_gui import VolatilityGUI
    from quant_research.gui.volatility_tabs import ModelPricing

    tab = ModelPricing(root, None, VolatilityGUI._chart, VolatilityGUI._textbox, VolatilityGUI._write)
    tab.vars["stock1"].set("Microsoft (MSFT)")
    assert tab.read()["tickers"] == ["MSFT"]
    tab.vars["stock3"].set("Apple (AAPL)")
    assert tab.read()["tickers"] == ["MSFT", "AAPL"]
    tab.vars["stock2"].set("Microsoft (MSFT)")
    with pytest.raises(ValueError, match="different stocks"):
        tab.read()


def test_every_parameter_has_a_help_bubble(root, errors, monkeypatch, tmp_path):
    from quant_research.gui import (
        cb_pricing_gui, hedging_gui, option_pricing_gui, structured_products_gui, volatility_gui,
    )
    from quant_research.gui.help_bubbles import meaning

    monkeypatch.setattr(volatility_gui, "DATA", tmp_path)
    monkeypatch.setattr(structured_products_gui._ProductTab, "calculate", lambda self: None)

    def names(widget):
        children = widget.winfo_children()
        for label, field in zip(children, children[1:]):
            if label.winfo_class() == "TLabel" and field.winfo_class() in ("TEntry", "TCombobox"):
                yield label.cget("text")
        for child in children:
            if child.winfo_class() == "TCheckbutton":
                yield child.cget("text")
            yield from names(child)

    for gui in (option_pricing_gui.OptionPricingGUI, cb_pricing_gui.CBPricingGUI, hedging_gui.HedgingGUI,
                structured_products_gui.StructuredProductsGUI, volatility_gui.VolatilityGUI):
        window = tk.Toplevel(root)
        gui(window)
        found = list(names(window))
        assert len(found) > 10
        assert not [name for name in found if not meaning(name)]
    assert meaning("Mean reversion κ: 1.933") and meaning("Calculating…") is None


def test_help_bubble_waits_then_disappears(root):
    from quant_research.gui.help_bubbles import HelpBubbles

    root.deiconify()
    label = tk.ttk.Label(root, text="Costs (bps)")
    label.pack()
    root.update()
    bubbles = HelpBubbles(root, delay=200)
    label.event_generate("<Enter>")
    root.update()
    assert bubbles.bubble is None  # not before the delay
    wait_until(root, lambda: bubbles.bubble is not None, 10)
    label.event_generate("<Leave>")
    root.update()
    assert bubbles.bubble is None
    label.event_generate("<Enter>")
    label.event_generate("<Leave>")
    time.sleep(0.3)
    root.update()
    assert bubbles.bubble is None
