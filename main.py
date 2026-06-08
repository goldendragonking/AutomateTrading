"""
Live paper-trading entry point.

Runs a strategy against a market-data feed and SIMULATES trades — no real orders.

Two modes:
  --simulate  Replays historical bars through the full live pipeline. Needs NO
              credentials and NO market hours. Use this to validate the engine.
  --live      Connects to the Sharekhan WebSocket for real-time ticks. Needs your
              credentials in config/.env and runs during market hours.

Examples:
  python main.py --simulate --symbols SBIN,TCS --years 2
  python main.py --live --symbols SBIN,TCS --intraday
"""
from __future__ import annotations

import argparse

from backtest.costs import CostModel, Product
from backtest.engine import load_watchlist
from strategies.examples.ma_crossover import MACrossover
from engine.risk import RiskManager
from engine.runner import Runner
from storage.db import Store


def build_runner(symbols, args, store) -> Runner:
    costs = CostModel(product=Product(args.product))
    risk = RiskManager(
        capital_per_trade=args.per_trade,
        max_open_positions=args.max_positions,
        daily_loss_limit=args.daily_loss_limit,
        intraday=args.intraday,
    )
    factory = lambda: MACrossover(fast=args.fast, slow=args.slow)
    interval = "D" if args.simulate else args.interval
    return Runner(symbols, factory, costs, risk, args.capital, store, interval=interval)


def run_simulate(symbols, args, runner) -> None:
    from data.feed import SimulatedFeed
    print(f"\n[SIMULATE] {len(symbols)} symbol(s), {args.years}yr replayed through the live engine.\n")
    feed = SimulatedFeed(symbols, years=args.years)
    feed.on_tick(runner.on_tick)
    feed.start()
    runner.finish()


def run_live(symbols, args, runner) -> None:
    from data.client import interactive_login
    from data.feed import SharekhanLiveFeed

    print(f"\n[LIVE] Connecting to Sharekhan for {len(symbols)} symbol(s). No real orders will be placed.\n")
    access_token = interactive_login()

    # TODO: resolve each symbol to its Sharekhan scrip code via SharekhanConnect.master().
    # Until then, supply scrip codes in config (symbol:scrip). Placeholder mapping:
    subscriptions = [{"symbol": s, "scrip": s, "exchange": "NC"} for s in symbols]
    print("  NOTE: live mode needs real scrip codes per symbol (via master()). "
          "Print a raw tick and adjust data/feed.SharekhanLiveFeed._parse if fields differ.")

    feed = SharekhanLiveFeed(access_token, subscriptions)
    feed.on_tick(runner.on_tick)
    feed.start()  # blocks in the websocket loop


def main() -> None:
    ap = argparse.ArgumentParser(description="Paper-trade a strategy (simulated or live). No real orders.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--simulate", action="store_true", help="Replay history through the live engine.")
    mode.add_argument("--live", action="store_true", help="Connect to Sharekhan real-time feed.")

    ap.add_argument("--symbols", help="Comma-separated symbols (default: watchlist).")
    ap.add_argument("--capital", type=float, default=500_000, help="Total virtual capital.")
    ap.add_argument("--per-trade", type=float, default=100_000, help="Capital per position.")
    ap.add_argument("--max-positions", type=int, default=5)
    ap.add_argument("--daily-loss-limit", type=float, default=0.0, help="0 = off.")
    ap.add_argument("--product", choices=["DELIVERY", "INTRADAY"], default="DELIVERY")
    ap.add_argument("--intraday", action="store_true", help="Force square-off near close.")
    ap.add_argument("--interval", default="5min", help="Live bar interval (e.g. 1min, 5min). Sim uses daily.")
    ap.add_argument("--years", type=int, default=2, help="Sim mode: years of history to replay.")
    ap.add_argument("--fast", type=int, default=20)
    ap.add_argument("--slow", type=int, default=50)
    args = ap.parse_args()

    symbols = ([s.strip().upper() for s in args.symbols.split(",") if s.strip()]
               if args.symbols else load_watchlist())
    if not symbols:
        print("No symbols. Add some to config/watchlist.txt or pass --symbols.")
        return

    store = Store()
    runner = build_runner(symbols, args, store)

    try:
        if args.simulate:
            run_simulate(symbols, args, runner)
        else:
            run_live(symbols, args, runner)
    finally:
        s = runner.summary()
        print("\n" + "=" * 50)
        print("  PAPER-TRADING SUMMARY (simulated money)")
        print("=" * 50)
        print(f"  Starting capital : Rs {s['starting_cash']:,.0f}")
        print(f"  Ending equity    : Rs {s['equity']:,.0f}")
        print(f"  Realized P&L     : Rs {s['realized_pnl']:,.0f}")
        print(f"  Unrealized P&L   : Rs {s['unrealized_pnl']:,.0f}")
        print(f"  Fills            : {s['fills']}")
        print(f"  Open positions   : {s['open_positions'] or 'none'}")
        store.close()


if __name__ == "__main__":
    main()
