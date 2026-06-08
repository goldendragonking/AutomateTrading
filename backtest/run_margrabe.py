"""
Headless runner for the Margrabe cross-sectional alpha (yfinance data).

    python -m backtest.run_margrabe                          # Nifty-50, 5y, defaults
    python -m backtest.run_margrabe --years 8 --jump-power 8 --neutralize sector
    python -m backtest.run_margrabe --universe watchlist --product INTRADAY

Prints the scorecard and saves an equity/drawdown chart + CSVs under output/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:                                  # keep nice output without crashing the cp1252 console
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from backtest.alpha_backtest import run_alpha_backtest, format_report
from backtest.costs import CostModel, Product
from data import yf_panel
from strategies.margrabe import margrabe_alpha

_OUT = Path(__file__).resolve().parents[1] / "output"


def _watchlist_universe():
    """The hand-curated config/watchlist.txt names + their sector headers."""
    from backtest.engine import load_watchlist, load_watchlist_sectors
    syms = load_watchlist()
    sectors = load_watchlist_sectors()
    return syms, {s: sectors.get(s, "Other") for s in syms}


def main() -> None:
    ap = argparse.ArgumentParser(description="Backtest the Margrabe cross-sectional alpha on yfinance data.")
    ap.add_argument("--universe", choices=["nifty50", "watchlist"], default="nifty50")
    ap.add_argument("--years", type=int, default=5)
    ap.add_argument("--capital", type=float, default=1_000_000)
    ap.add_argument("--product", choices=["DELIVERY", "INTRADAY"], default="DELIVERY")
    ap.add_argument("--neutralize", choices=["market", "sector", "none"], default="market")
    ap.add_argument("--jump-power", type=int, default=6, help="The `6` in (1+returns)^6. Higher = trades on smaller moves.")
    ap.add_argument("--decay", type=int, default=120)
    ap.add_argument("--max-gross", type=float, default=None, help="Cap on sum|w| (default: the alpha's own scale).")
    ap.add_argument("--book-size", type=float, default=None,
                    help="Sizing overlay: deploy this gross exposure on signal days (e.g. 1.0). Off = faithful.")
    ap.add_argument("--refresh", action="store_true", help="Force a fresh yfinance download (ignore the cache).")
    args = ap.parse_args()

    symbols, sector_map = (_watchlist_universe() if args.universe == "watchlist" else (None, None))

    print(f"Loading {args.years}y of daily data (yfinance, cached after first run) [{args.universe}]...")
    panel, sectors, meta = yf_panel.load_panel(symbols=symbols, years=args.years,
                                               sector_map=sector_map, refresh=args.refresh)
    src = "from cache" if meta.get("cached") else "fresh download"
    print(f"  got {meta['n_stocks']} stocks ({src}), {meta['n_days']} days "
          f"({meta['start']} -> {meta['end']})"
          + (f"; dropped {meta['dropped']}" if meta["dropped"] else ""))

    alpha = margrabe_alpha(panel, sectors, jump_power=args.jump_power, decay=args.decay)
    result = run_alpha_backtest(
        alpha, panel,
        costs=CostModel(product=Product(args.product)),
        capital=args.capital,
        neutralization=args.neutralize,
        sectors=sectors,
        max_gross=args.max_gross,
        book_size=args.book_size,
    )

    print("\n" + format_report(result, meta))

    # Save artifacts.
    _OUT.mkdir(exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), height_ratios=[3, 1], sharex=True)
    result.equity.plot(ax=ax1, color="#1f77b4", lw=1.3)
    ax1.set_title("Margrabe alpha — equity (Rs)")
    ax1.grid(alpha=0.3)
    (result.drawdown * 100).plot(ax=ax2, color="#d62728", lw=1.0)
    ax2.fill_between(result.drawdown.index, result.drawdown * 100, 0, color="#d62728", alpha=0.25)
    ax2.set_title("Drawdown (%)")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(_OUT / "margrabe_equity.png", dpi=110)
    result.equity.rename("equity").to_csv(_OUT / "margrabe_equity.csv")
    result.book.to_csv(_OUT / "margrabe_latest_book.csv")
    pd.Series(result.metrics).to_csv(_OUT / "margrabe_metrics.csv", header=["value"])
    print(f"\nSaved chart + CSVs to {_OUT}")


if __name__ == "__main__":
    main()
