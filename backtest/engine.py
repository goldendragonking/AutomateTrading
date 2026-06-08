"""
The backtest engine.

Run it and it will:
  1. Let you CHOOSE which stocks to test (from your watchlist or typed in).
  2. Download 5 years of free daily data for each.
  3. Replay that history through your strategy, one bar at a time.
  4. Simulate every buy/sell with realistic costs.
  5. Print an honest scorecard (net P&L, Sharpe, drawdown, ...).

Usage:
  python -m backtest.engine                  # interactive: pick stocks from a menu
  python -m backtest.engine --symbols TCS,SBIN
  python -m backtest.engine --all --years 5 --product INTRADAY
"""
from __future__ import annotations

import argparse
from pathlib import Path

from data.historical import eod_fetcher
from strategies.base import Bar, Action
from strategies.examples.ma_crossover import MACrossover
from backtest.costs import CostModel, Product
from backtest.metrics import Trade, summarize, print_report

_WATCHLIST = Path(__file__).resolve().parents[1] / "config" / "watchlist.txt"


# ── Stock selection ───────────────────────────────────────────────────────────

def load_watchlist() -> list[str]:
    if not _WATCHLIST.exists():
        return []
    out = []
    for line in _WATCHLIST.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line.upper())
    return out


def load_watchlist_sectors() -> dict[str, str]:
    """
    Parse the watchlist's `# -- Sector --` headers into a {symbol: sector} map.
    Used for sector-neutral alphas. Symbols under no header map to 'Other'.
    """
    sectors: dict[str, str] = {}
    if not _WATCHLIST.exists():
        return sectors
    try:
        text = _WATCHLIST.read_text(encoding="utf-8")
    except Exception:
        text = _WATCHLIST.read_text()
    current = "Other"
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if "─" in line:   # a box-drawing header like:  # -- IT --
                name = line.lstrip("#").strip().strip("─").strip()
                if name:
                    current = name
            continue
        sectors[line.upper()] = current
    return sectors


def choose_stocks(watchlist: list[str]) -> list[str]:
    """Interactive picker shown before the backtest runs."""
    print("\nChoose stocks to backtest:")
    for i, sym in enumerate(watchlist, 1):
        print(f"  {i:>2}. {sym}")
    print("   a. ALL of the above")
    print("   (or type your own symbols, comma-separated, e.g. WIPRO,BAJFINANCE)")

    raw = input("\nYour choice > ").strip()
    if not raw:
        return []
    if raw.lower() == "a":
        return watchlist

    chosen = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if token.isdigit() and 1 <= int(token) <= len(watchlist):
            chosen.append(watchlist[int(token) - 1])
        else:
            chosen.append(token.upper())
    # de-dupe, keep order
    seen = set()
    return [s for s in chosen if not (s in seen or seen.add(s))]


# ── The simulation (long-only) ─────────────────────────────────────────────────

def simulate(df, symbol: str, strategy, costs: CostModel, capital: float, warmup: int = 0) -> tuple[list[Trade], list[float]]:
    """
    Core loop: replay the bars in `df` through `strategy`. Reusable on any slice.

    `warmup`: feed the first N bars to the strategy to build up its internal state
    (e.g. moving averages) WITHOUT trading or recording them. Used by walk-forward
    so an out-of-sample window starts with a warmed-up strategy, not a cold one.
    """
    strategy.reset()

    cash = capital
    position_qty = 0
    entry_price = 0.0
    entry_date = None
    trades: list[Trade] = []
    equity_curve: list[float] = []

    for i, row in enumerate(df.itertuples(index=False)):
        bar = Bar(
            date=row.date, open=row.open, high=row.high, low=row.low,
            close=row.close, volume=row.volume, symbol=symbol,
        )
        signal = strategy.on_bar(bar)

        # During warmup we only build strategy state; no trading, no equity record.
        if i < warmup:
            continue

        # Enter long on BUY when flat.
        if signal.action == Action.BUY and position_qty == 0:
            fill = costs.fill_price(bar.close, is_buy=True)
            qty = int(cash // (fill * (1 + 0.001)))  # leave a little for charges
            if qty > 0:
                charge = costs.charges(fill, qty, is_sell=False)
                cash -= fill * qty + charge
                position_qty, entry_price, entry_date = qty, fill, bar.date

        # Exit long on SELL when holding.
        elif signal.action == Action.SELL and position_qty > 0:
            fill = costs.fill_price(bar.close, is_buy=False)
            charge = costs.charges(fill, position_qty, is_sell=True)
            proceeds = fill * position_qty - charge
            cost_basis = entry_price * position_qty + costs.charges(entry_price, position_qty, is_sell=False)
            cash += proceeds
            trades.append(Trade(
                symbol=symbol, entry_date=entry_date, exit_date=bar.date,
                entry_price=entry_price, exit_price=fill,
                quantity=position_qty, pnl=proceeds - cost_basis,
            ))
            position_qty, entry_price, entry_date = 0, 0.0, None

        # Mark-to-market account value for the equity curve.
        equity_curve.append(cash + position_qty * bar.close)

    return trades, equity_curve


def run_one(symbol: str, strategy, costs: CostModel, years: int, capital: float) -> tuple[list[Trade], list[float]]:
    """Fetch a symbol's history and backtest it (convenience wrapper around simulate)."""
    df = eod_fetcher.fetch(symbol, years=years)
    return simulate(df, symbol, strategy, costs, capital)


def run_portfolio_cli(symbols, args, costs: CostModel) -> None:
    """Shared-capital-pool backtest, printed for the terminal."""
    from backtest.portfolio_backtest import run_portfolio

    mw = args.max_weight / 100.0
    print(f"\nPortfolio backtest: {len(symbols)} stock(s) sharing Rs {args.capital:,.0f}, "
          f"{args.years}yr, {args.product}, max {args.max_weight:.0f}% per stock.")

    res = run_portfolio(symbols, lambda: MACrossover(args.fast, args.slow),
                        costs, args.capital, max_weight=mw, years=args.years)
    if res.get("error"):
        print("  " + res["error"])
        return

    m = summarize(res["trades"], res["equity_curve"], args.capital)
    print_report(f"PORTFOLIO ({len(res['symbols_used'])} stocks)", m)

    print(f"\n     Per-stock contribution to P&L:")
    print(f"     {'symbol':<12}{'trades':>7}{'net P&L':>14}{'turnover':>16}  open")
    for r in res["per_symbol"]:
        flag = "  *" if r["open_now"] else ""
        print(f"     {r['symbol']:<12}{r['trades']:>7}{r['net_pnl']:>14,.0f}{r['turnover']:>16,.0f}{flag}")

    print("\n  Reminder: positive here is necessary, not sufficient. Next steps:")
    print("  walk-forward test (analysis/) then live paper-trade (engine/).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Backtest a strategy on 5 years of daily data.")
    ap.add_argument("--symbols", help="Comma-separated symbols; skips the picker.")
    ap.add_argument("--all", action="store_true", help="Use the whole watchlist.")
    ap.add_argument("--years", type=int, default=5)
    ap.add_argument("--capital", type=float, default=100_000, help="Starting capital per stock (Rs).")
    ap.add_argument("--product", choices=["DELIVERY", "INTRADAY"], default="DELIVERY")
    ap.add_argument("--fast", type=int, default=20, help="Fast MA window.")
    ap.add_argument("--slow", type=int, default=50, help="Slow MA window.")
    ap.add_argument("--portfolio", action="store_true",
                    help="Shared-capital-pool model: all stocks share --capital, with a per-stock weight cap.")
    ap.add_argument("--max-weight", type=float, default=10.0,
                    help="Portfolio mode: max %% of capital per stock at entry (default 10).")
    args = ap.parse_args()

    watchlist = load_watchlist()

    if args.symbols:
        symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    elif args.all:
        symbols = watchlist
    else:
        symbols = choose_stocks(watchlist)

    if not symbols:
        print("No stocks selected. Nothing to do.")
        return

    costs = CostModel(product=Product(args.product))

    if args.portfolio:
        run_portfolio_cli(symbols, args, costs)
        return

    strategy = MACrossover(fast=args.fast, slow=args.slow)
    print(f"\nBacktesting '{strategy.name}' on {len(symbols)} stock(s), "
          f"{args.years}yr, {args.product}, Rs {args.capital:,.0f} each.")

    portfolio_pnl = 0.0
    portfolio_turnover = 0.0
    spans = []
    for sym in symbols:
        try:
            trades, curve = run_one(sym, strategy, costs, args.years, args.capital)
        except Exception as e:
            print(f"\n  -- {sym}: skipped ({e})")
            continue
        m = summarize(trades, curve, args.capital)
        print_report(sym, m)
        portfolio_pnl += m.get("net_pnl", 0.0)
        portfolio_turnover += m.get("turnover", 0.0)
        if m.get("years"):
            spans.append(m["years"])

    avg_years = (sum(spans) / len(spans)) if spans else 0.0
    invested = args.capital * len(spans)
    ann_pnl = (portfolio_pnl / avg_years) if avg_years else 0.0
    print("\n" + "=" * 52)
    print(f"  TOTAL across selection ({len(spans)} stock(s), ~{avg_years:.1f} yrs)")
    print("=" * 52)
    print(f"     Net P&L (whole period): Rs {portfolio_pnl:>14,.2f}")
    print(f"     Turnover (whole period):Rs {portfolio_turnover:>14,.2f}")
    print(f"     P&L / year (annualised):Rs {ann_pnl:>14,.2f}")
    if invested:
        print(f"     Return on capital:      {portfolio_pnl / invested * 100:+.2f}% total, "
              f"{(ann_pnl / invested * 100):+.2f}% / year")
    print("\n  Reminder: positive here is necessary, not sufficient. Next steps:")
    print("  walk-forward test (analysis/) then live paper-trade (engine/).")


if __name__ == "__main__":
    main()
