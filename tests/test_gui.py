"""The menu and every application open and compute. Skipped without a display."""

import importlib
import time
import tkinter as tk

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


def test_volatility_application_starts_without_data(root, errors, monkeypatch, tmp_path):
    from quant_research.gui import volatility_gui

    monkeypatch.setattr(volatility_gui, "DATA", tmp_path)
    app = volatility_gui.VolatilityGUI(tk.Toplevel(root))
    root.update()
    assert "Download" in app.status.cget("text") and not errors
