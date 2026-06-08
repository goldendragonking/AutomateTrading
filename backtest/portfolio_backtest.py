"""
Shared-capital-pool portfolio backtest.

`backtest/engine.py` tests each stock independently, each with its own capital.
This is different and more realistic: ALL selected stocks share ONE cash pool,
and the market is simulated day by day across every name at once.

A position-WEIGHT CAP enforces diversification: when entering a stock, the engine
will not deploy more than `max_weight` (default 10%) of the portfolio's current
equity into that single name. So no one stock can dominate the portfolio.

Long-only, one open position per symbol (same convention as the other engine).
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from data.historical import eod_fetcher
from strategies.base import Bar, Action
from backtest.costs import CostModel
from backtest.metrics import Trade


@dataclass
class _Open:
    qty: int
    entry_price: float
    entry_date: object


def run_portfolio(symbols, strategy_factory, costs: CostModel, total_capital: float,
                  max_weight: float = 0.10, years: int = 5) -> dict:
    # 1. Load each symbol's daily bars, indexed by date.
    frames: dict[str, pd.DataFrame] = {}
    for s in symbols:
        try:
            df = eod_fetcher.fetch(s, years=years)
            frames[s] = df.set_index(pd.to_datetime(df["date"]))
        except Exception:
            continue
    if not frames:
        return {"error": "No data for any of the selected symbols."}

    # 2. Master timeline = every trading day any symbol has.
    all_dates = sorted(set().union(*[set(f.index) for f in frames.values()]))

    strategies = {s: strategy_factory() for s in frames}
    cash = total_capital
    open_pos: dict[str, _Open] = {}
    last_price: dict[str, float] = {}
    trades: list[Trade] = []

    per_pnl = {s: 0.0 for s in frames}
    per_turnover = {s: 0.0 for s in frames}
    per_trades = {s: 0 for s in frames}

    equity_curve: list[float] = []
    equity_index: list = []

    def equity() -> float:
        return cash + sum(p.qty * last_price.get(s, p.entry_price) for s, p in open_pos.items())

    # 3. Walk the timeline.
    for d in all_dates:
        todays = []
        for s, f in frames.items():
            if d not in f.index:
                continue
            row = f.loc[d]
            if isinstance(row, pd.DataFrame):   # duplicate date safety
                row = row.iloc[0]
            bar = Bar(date=d, open=row["open"], high=row["high"], low=row["low"],
                      close=row["close"], volume=row.get("volume", 0), symbol=s)
            last_price[s] = bar.close
            todays.append((s, strategies[s].on_bar(bar), bar.close))

        # SELLS first — frees up cash for the day's buys.
        for s, sig, price in todays:
            if sig.action == Action.SELL and s in open_pos:
                pos = open_pos.pop(s)
                fill = costs.fill_price(price, is_buy=False)
                sell_charge = costs.charges(fill, pos.qty, is_sell=True)
                proceeds = fill * pos.qty - sell_charge
                cost_basis = pos.entry_price * pos.qty + costs.charges(pos.entry_price, pos.qty, is_sell=False)
                pnl = proceeds - cost_basis
                cash += proceeds
                trades.append(Trade(s, pos.entry_date, d, pos.entry_price, fill, pos.qty, pnl))
                per_pnl[s] += pnl
                per_turnover[s] += pos.entry_price * pos.qty + fill * pos.qty
                per_trades[s] += 1

        # Weight cap is measured against equity at the start of buying.
        equity_at_buys = equity()
        cap_per_name = max_weight * equity_at_buys

        # BUYS — each new position limited to the weight cap AND available cash.
        for s, sig, price in todays:
            if sig.action == Action.BUY and s not in open_pos:
                fill = costs.fill_price(price, is_buy=True)
                alloc = min(cap_per_name, cash)
                qty = int(alloc // (fill * 1.001))
                if qty <= 0:
                    continue
                charge = costs.charges(fill, qty, is_sell=False)
                cost = fill * qty + charge
                if cost > cash:
                    continue
                cash -= cost
                open_pos[s] = _Open(qty=qty, entry_price=fill, entry_date=d)

        # Mark-to-market end of day.
        equity_curve.append(equity())
        equity_index.append(d)

    per_symbol = sorted(
        ({"symbol": s, "trades": int(per_trades[s]), "net_pnl": round(float(per_pnl[s]), 2),
          "turnover": round(float(per_turnover[s]), 2), "open_now": s in open_pos}
         for s in frames),
        key=lambda r: r["net_pnl"], reverse=True,
    )

    return {
        "trades": trades,
        "equity_curve": equity_curve,
        "equity_index": equity_index,
        "per_symbol": per_symbol,
        "symbols_used": list(frames.keys()),
        "max_weight": max_weight,
        "total_capital": total_capital,
    }
