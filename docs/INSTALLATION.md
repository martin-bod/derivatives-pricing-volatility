# Installation

You need [Python 3.14](https://www.python.org/downloads/) or later, with Tkinter. The python.org installers for macOS and Windows include it. With Homebrew, run `brew install python-tk@3.14`; on Debian or Ubuntu, install the `python3-tk` package.

## macOS and Linux

```bash
git clone https://github.com/martin-bod/derivatives-pricing-volatility.git
cd derivatives-pricing-volatility
python3.14 -m venv ~/venvs/quant_research
source ~/venvs/quant_research/bin/activate
pip install -r requirements.txt
pip install -e .
python run_gui_Menu.py
```

## Windows

```powershell
git clone https://github.com/martin-bod/derivatives-pricing-volatility.git
cd derivatives-pricing-volatility
py -3.14 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python run_gui_Menu.py
```

## macOS applications

`Derivatives Menu.app` and the other `.app` files are shortcuts to the same Python programs. They only work:

- inside the project folder, because they look for the code next to them;
- with the environment in `~/venvs/quant_research`, as above.

They are not signed by a registered developer. If macOS refuses to open one, go to System Settings > Privacy & Security and choose Open Anyway.

## Market data

Yahoo Finance data cannot be redistributed, so the repository contains none. The applications download what they need into `00_Data/raw`:

- **Volatility Models**: type a ticker and press *Download from Yahoo*.
- **Structured Products**: choose a stock in the list; its options are downloaded at the first calculation.
- **Hedging & P&L**: prices are downloaded when you choose a past period.

Option quotes are only reliable while the US market is open (9:30 to 16:00 in New York, usually 15:30 to 22:00 in Paris). Outside these hours many quotes are zero.

The notebooks use snapshots of December 2026. With other data they still run, but the figures will differ from the comments.

## Tests

```bash
pytest
```

The tests need neither a connection nor market data. Windows open for a moment, because the interfaces are tested too.

## Problems

| Message | Solution |
|---|---|
| `No module named '_tkinter'` | Install Tkinter, see the first paragraph |
| `No module named 'quant_research'` | Activate the environment and run `pip install -e .` in the project folder |
| A `.app` does nothing | Read its log in `/tmp`, for example `/tmp/derivatives-menu-gui.log` |
| An application opened from the menu stops | The menu shows the last lines of its log and where to find it |
