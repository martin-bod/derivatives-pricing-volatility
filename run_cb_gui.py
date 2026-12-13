#!/usr/bin/env python
"""Launch the Convertible Bond Pricing GUI."""

from quant_research.gui.cb_pricing_gui import CBPricingGUI
import tkinter as tk


if __name__ == "__main__":
    root = tk.Tk()
    app = CBPricingGUI(root)
    root.mainloop()
