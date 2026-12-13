#!/usr/bin/env python
"""Launch the Option Pricing GUI."""

from quant_research.gui.option_pricing_gui import OptionPricingGUI
import tkinter as tk


if __name__ == "__main__":
    root = tk.Tk()
    app = OptionPricingGUI(root)
    root.mainloop()
