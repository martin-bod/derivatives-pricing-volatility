"""Menu of the project: preview each application and open it in its own window."""

import os
import subprocess
import sys
import tempfile
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[3]
SCREENSHOTS = ROOT / "docs" / "screenshots"


@dataclass(frozen=True)
class Application:
    name: str
    module: str
    courses: str  # folder of the matching notebooks
    summary: str
    views: tuple  # (caption, file name in docs/screenshots)

    @property
    def log(self):
        return Path(tempfile.gettempdir()) / f"{self.module.rsplit('.', 1)[-1]}.log"


APPLICATIONS = (
    Application(
        "Vanilla Options", "quant_research.gui.option_pricing_gui", "01_Vanilla_Options",
        "European and American calls and puts with five methods: Black-Scholes, binomial and trinomial trees, "
        "Monte Carlo and PDE. Greeks, comparison of the methods and convergence.",
        (("Price and Greeks", "vanilla_options.png"), ("Model comparison", "vanilla_comparison.png"),
         ("Convergence", "vanilla_convergence.png"))),
    Application(
        "Convertible Bonds", "quant_research.gui.cb_pricing_gui", "02_Convertible_Bonds",
        "A simple convertible bond with four methods: price, bond floor, parity, conversion premium and Greeks.",
        (("Price and Greeks", "convertible_bonds.png"), ("Model comparison", "convertible_comparison.png"))),
    Application(
        "Structured Products", "quant_research.gui.structured_products_gui", "03_Structured_Products",
        "Barrier and digital options, reverse convertibles, Athena and Phoenix autocalls, worst-of and best-of. "
        "Notes can be priced on ten large US stocks with Yahoo Finance quotes.",
        (("Autocall", "structured_autocall.png"), ("Barrier option", "structured_barrier.png"),
         ("Worst-of on two stocks", "structured_worst_of.png"))),
    Application(
        "Volatility Models", "quant_research.gui.volatility_gui", "04_Volatility_Models",
        "Smile calibration on real quotes: Merton, Heston, Bates, SABR, SSVI. Local volatility surface, GARCH, "
        "and the price of one product under every model.",
        (("Smile and calibration", "volatility_smile.png"), ("Model lab", "volatility_lab.png"),
         ("Worst-of under each model", "volatility_pricing.png"),
         ("Surface and local volatility", "volatility_surface.png"), ("GARCH", "volatility_garch.png"))),
    Application(
        "Hedging & P&L", "quant_research.gui.hedging_gui", "05_Hedging_and_PnL",
        "Delta hedging of an option strategy with costs, daily P&L explained by Greeks, backtest on past prices, "
        "and hedging of an autocall near its barrier.",
        (("Hedged straddle, March 2020", "hedging_option.png"), ("Backtest", "hedging_backtest.png"),
         ("Autocall", "hedging_autocall.png"))),
)


def launch(application):
    """Start an application in its own process; it keeps running if the menu is closed."""
    paths = [str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]
    environment = os.environ | {"PYTHONPATH": os.pathsep.join(p for p in paths if p)}
    with open(application.log, "w") as log:
        return subprocess.Popen([sys.executable, "-m", application.module], cwd=ROOT, env=environment,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def open_folder(path):
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


class MenuGUI:
    def __init__(self, root):
        self.root = root
        self.processes = {}  # application name -> running process
        self.view = 0
        self.image = self.photo = None
        root.title("Derivatives Pricing & Volatility")
        root.geometry("1240x800")
        root.minsize(980, 640)

        left = ttk.Frame(root, padding=(16, 16, 8, 16))
        left.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Label(left, text="Applications", font=("Helvetica", 20, "bold")).pack(anchor=tk.W, pady=(0, 10))
        ttk.Style(root).configure("Menu.Treeview", rowheight=44, font=("Helvetica", 15))
        self.list = ttk.Treeview(left, columns=("status",), show="tree", selectmode="browse", style="Menu.Treeview",
                                 height=len(APPLICATIONS))
        self.list.column("#0", width=210)
        self.list.column("status", width=70, anchor=tk.E)
        for i, application in enumerate(APPLICATIONS):
            self.list.insert("", tk.END, iid=str(i), text=application.name)
        self.list.pack(fill=tk.X)
        ttk.Label(left, wraplength=280, justify=tk.LEFT, text=(
            "Double-click a line, or press Open. Every application runs on its own: you can open several at once, "
            "and they stay open when this menu is closed.\n\nIn an application, keep the pointer on the name of a "
            "parameter for two seconds to read what it means.")).pack(anchor=tk.W, pady=14)

        right = ttk.Frame(root, padding=(8, 16, 16, 16))
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        header = ttk.Frame(right)
        header.pack(fill=tk.X)
        self.title = ttk.Label(header, font=("Helvetica", 20, "bold"))
        self.title.pack(side=tk.LEFT)
        self.courses_button = ttk.Button(header, text="Course folder", command=self.open_courses)
        self.close_button = ttk.Button(header, text="Close", command=self.close)
        self.open_button = ttk.Button(header, text="Open", command=self.open, default=tk.ACTIVE)
        for button in (self.courses_button, self.close_button, self.open_button):
            button.pack(side=tk.RIGHT, padx=(8, 0))
        self.summary = ttk.Label(right, justify=tk.LEFT, font=("Helvetica", 14))
        self.summary.pack(fill=tk.X, pady=(8, 10))

        bar = ttk.Frame(right)
        bar.pack()
        ttk.Button(bar, text="◀", width=3, command=lambda: self.turn(-1)).pack(side=tk.LEFT)
        self.caption = ttk.Label(bar, width=38, anchor=tk.CENTER)
        self.caption.pack(side=tk.LEFT, padx=6)
        ttk.Button(bar, text="▶", width=3, command=lambda: self.turn(1)).pack(side=tk.LEFT)
        self.preview = tk.Canvas(right, highlightthickness=0)
        self.preview.pack(fill=tk.BOTH, expand=True, pady=(10, 0))

        self.list.bind("<<TreeviewSelect>>", lambda _event: self.select())
        self.list.bind("<Double-1>", lambda event: self.list.identify_row(event.y) and self.open())
        self.preview.bind("<Configure>", lambda _event: self.draw())
        right.bind("<Configure>", lambda event: self.summary.config(wraplength=max(event.width - 40, 200)))
        root.bind("<Return>", lambda _event: self.open())
        self.list.selection_set("0")
        self.watch()

    @property
    def application(self):
        return APPLICATIONS[int(self.list.selection()[0])]

    # -- preview --------------------------------------------------------------
    def select(self):
        self.title.config(text=self.application.name)
        self.summary.config(text=self.application.summary)
        self.courses_button.state(["!disabled" if (ROOT / self.application.courses).is_dir() else "disabled"])
        self.view = 0
        self.show()
        self.refresh()

    def turn(self, step):
        self.view = (self.view + step) % len(self.application.views)
        self.show()

    def show(self):
        caption, file = self.application.views[self.view]
        self.caption.config(text=f"{caption}  ({self.view + 1}/{len(self.application.views)})")
        path = SCREENSHOTS / file
        self.image = Image.open(path).convert("RGB") if path.exists() else None
        self.draw()

    def draw(self):
        self.preview.delete("all")
        width, height = self.preview.winfo_width(), self.preview.winfo_height()
        if width < 50 or height < 50:
            return
        if self.image is None:
            self.preview.create_text(width / 2, height / 2, text="No preview available", fill="gray")
            return
        scale = min(width / self.image.width, height / self.image.height, 1)
        size = max(round(self.image.width * scale), 1), max(round(self.image.height * scale), 1)
        self.photo = ImageTk.PhotoImage(self.image.resize(size, Image.Resampling.LANCZOS), master=self.root)
        self.preview.create_image(width / 2, 0, image=self.photo, anchor=tk.N)

    # -- processes --------------------------------------------------------------
    def open(self):
        application = self.application
        if application.name not in self.processes:
            try:
                self.processes[application.name] = launch(application)
            except OSError as error:
                messagebox.showerror(application.name, str(error))
        self.refresh()

    def close(self):
        process = self.processes.pop(self.application.name, None)
        if process is not None:
            process.terminate()
        self.refresh()

    def open_courses(self):
        open_folder(ROOT / self.application.courses)

    def refresh(self):
        for i, application in enumerate(APPLICATIONS):
            self.list.set(str(i), "status", "open" if application.name in self.processes else "")
        running = self.application.name in self.processes
        self.open_button.state(["disabled" if running else "!disabled"])
        self.close_button.state(["!disabled" if running else "disabled"])

    def watch(self):
        """Every half second, notice the applications that have stopped."""
        for application in APPLICATIONS:
            process = self.processes.get(application.name)
            if process is not None and process.poll() is not None:
                del self.processes[application.name]
                self.refresh()
                if process.returncode > 0:
                    lines = application.log.read_text(errors="replace").strip().splitlines()[-6:]
                    messagebox.showerror(application.name, "The application stopped with an error.\n\n"
                                         + "\n".join(lines) + f"\n\nFull log: {application.log}")
        self.root.after(500, self.watch)


def main():
    root = tk.Tk()
    MenuGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
