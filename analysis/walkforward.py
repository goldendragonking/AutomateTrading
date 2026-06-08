"""
Walk-forward analysis — the overfitting detector.

THE PROBLEM IT SOLVES
---------------------
If you try enough parameter combinations on past data, *something* will look
amazing — purely by luck. That "amazing" strategy then loses money live. This is
overfitting, and a single backtest cannot detect it.

HOW WALK-FORWARD CATCHES IT
---------------------------
We never judge a strategy on data it was tuned on. Instead:

    |---- train ----|-- test --|                      fold 1
            |---- train ----|-- test --|              fold 2
                    |---- train ----|-- test --|      fold 3   ...

  • TRAIN window: try many parameter sets, keep the BEST one.
  • TEST window:  run ONLY that best set on the *next* slice of data the
                  strategy has never seen. Record this "out-of-sample" (OOS) result.
  • Roll forward and repeat.

Then we stitch all the OOS pieces together. THAT honest, never-seen-it
performance is what matters — not the rosy in-sample (IS) numbers.

WHAT TO LOOK FOR
----------------
  • OOS net P&L still positive after costs?  -> promising.
  • Walk-Forward Efficiency (OOS return / IS return): closer to 1.0 = the edge
    generalizes. Near 0 or negative = the backtest was luck/overfit. Discard it.

Usage:
  python -m analysis.walkforward --symbols SBIN,TCS --years 5
  python -m analysis.walkforward --all --folds 4
"""
from __future__ import annotations

import argparse

from data.historical import eod_fetcher
from strategies.examples.ma_crossover import MACrossover
from backtest.costs import CostModel, Product
from backtest.engine import simulate, load_watchlist
from backtest.metrics import summarize

# Parameter sets the optimizer is allowed to choose from on each TRAIN window.
PARAM_GRID = [
    (f, s)
    for f in (5, 10, 20, 30)
    for s in (50, 100, 150, 200)
    if f < s
]

# Longest lookback any strategy in the grid needs, so we can warm it up properly.
_MAX_LOOKBACK = max(s for _, s in PARAM_GRID)


def _net_pnl(trades, curve, capital) -> float:
    return summarize(trades, curve, capital).get("net_pnl", 0.0)


def _best_params(df_train, symbol, costs, capital):
    """Try every parameter set on the training slice; return the most profitable."""
    best, best_pnl = None, float("-inf")
    for fast, slow in PARAM_GRID:
        trades, curve = simulate(df_train, symbol, MACrossover(fast, slow), costs, capital)
        pnl = _net_pnl(trades, curve, capital)
        if pnl > best_pnl:
            best, best_pnl = (fast, slow), pnl
    return best, best_pnl


def walk_forward(symbol: str, costs: CostModel, years: int, capital: float, folds: int) -> dict:
    df = eod_fetcher.fetch(symbol, years=years).reset_index(drop=True)
    n = len(df)
    if n < (folds + 1) * 60:
        return {"symbol": symbol, "error": "not enough data for this many folds"}

    # Anchored (expanding) walk-forward: train grows, test is the next equal slice.
    seg = n // (folds + 1)

    is_pnls, oos_trades_all, oos_capital_used = [], [], 0.0
    oos_equity: list[float] = []
    fold_rows = []

    for f in range(folds):
        train = df.iloc[: (f + 1) * seg]
        test = df.iloc[(f + 1) * seg : (f + 2) * seg]
        if len(test) < 30:
            continue

        (fast, slow), is_pnl = _best_params(train, symbol, costs, capital)
        is_pnls.append(is_pnl)

        # Out-of-sample: best params on unseen test data. We prepend a warmup
        # prefix (prior bars) so the strategy's averages are already "spun up"
        # when the unseen window begins. Trades are only counted in the window.
        test_start = (f + 1) * seg
        warmup = min(_MAX_LOOKBACK, test_start)
        warmed = df.iloc[test_start - warmup : (f + 2) * seg]
        oos_t, oos_c = simulate(warmed, symbol, MACrossover(fast, slow), costs, capital, warmup=warmup)
        oos_pnl = _net_pnl(oos_t, oos_c, capital)
        oos_trades_all.extend(oos_t)
        oos_equity.extend(oos_c)
        oos_capital_used = capital

        fold_rows.append({
            "fold": f + 1, "params": f"{fast}/{slow}",
            "is_pnl": round(is_pnl, 0), "oos_pnl": round(oos_pnl, 0),
            "oos_trades": len(oos_t),
        })

    oos_summary = summarize(oos_trades_all, oos_equity, oos_capital_used or capital)
    total_is = sum(is_pnls)
    total_oos = sum(r["oos_pnl"] for r in fold_rows)
    wfe = (total_oos / total_is) if total_is > 0 else 0.0

    return {
        "symbol": symbol,
        "folds": fold_rows,
        "is_total_pnl": round(total_is, 0),
        "oos_total_pnl": round(total_oos, 0),
        "walk_forward_efficiency": round(wfe, 2),
        "oos_summary": oos_summary,
    }


def _verdict(wfe: float, oos_pnl: float) -> str:
    if oos_pnl <= 0:
        return "REJECT - loses money out-of-sample"
    if wfe >= 0.5:
        return "PROMISING - edge holds up on unseen data"
    return "SUSPECT - in-sample looked good, out-of-sample faded (likely overfit)"


def print_report(r: dict) -> None:
    print(f"\n  == {r['symbol']} " + "=" * (38 - len(r['symbol'])))
    if r.get("error"):
        print(f"     skipped: {r['error']}")
        return
    print(f"     {'fold':<5}{'params':<10}{'in-sample':>12}{'out-of-sample':>16}{'trades':>9}")
    for row in r["folds"]:
        print(f"     {row['fold']:<5}{row['params']:<10}"
              f"{row['is_pnl']:>12,.0f}{row['oos_pnl']:>16,.0f}{row['oos_trades']:>9}")
    print(f"     {'-'*52}")
    print(f"     In-sample total P&L:      Rs {r['is_total_pnl']:>12,.0f}")
    print(f"     Out-of-sample total P&L:  Rs {r['oos_total_pnl']:>12,.0f}  <-- what's real")
    print(f"     Walk-forward efficiency:  {r['walk_forward_efficiency']:>6}   (OOS / IS)")
    print(f"     VERDICT: {_verdict(r['walk_forward_efficiency'], r['oos_total_pnl'])}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Walk-forward (out-of-sample) test to detect overfitting.")
    ap.add_argument("--symbols", help="Comma-separated symbols.")
    ap.add_argument("--all", action="store_true", help="Use the whole watchlist.")
    ap.add_argument("--years", type=int, default=5)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--capital", type=float, default=100_000)
    ap.add_argument("--product", choices=["DELIVERY", "INTRADAY"], default="DELIVERY")
    args = ap.parse_args()

    if args.symbols:
        symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    elif args.all:
        symbols = load_watchlist()
    else:
        from backtest.engine import choose_stocks
        symbols = choose_stocks(load_watchlist())

    if not symbols:
        print("No stocks selected.")
        return

    costs = CostModel(product=Product(args.product))
    print(f"\nWalk-forward test: {len(symbols)} stock(s), {args.years}yr, "
          f"{args.folds} folds, optimizing over {len(PARAM_GRID)} parameter sets.")

    for sym in symbols:
        try:
            print_report(walk_forward(sym, costs, args.years, args.capital, args.folds))
        except Exception as e:
            print(f"\n  == {sym}: skipped ({e})")

    print("\n  Note: 'out-of-sample' P&L is the trustworthy number. A strategy that")
    print("  shines in-sample but fades out-of-sample is overfit - don't trade it.")


if __name__ == "__main__":
    main()
