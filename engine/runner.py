"""
The runner: glues feed -> bars -> strategy -> paper broker -> portfolio -> storage.

One Runner drives a whole session. It's source-agnostic: feed it ticks from the
SimulatedFeed (offline test) or the SharekhanLiveFeed (real-time) — the logic is
identical, which is the whole point.
"""
from __future__ import annotations

from typing import Callable

from data.bars import BarAggregator
from data.feed import Tick
from strategies.base import Bar, Action
from engine.portfolio import Portfolio
from engine.paper_broker import PaperBroker
from engine.risk import RiskManager
from backtest.costs import CostModel


class Runner:
    def __init__(self, symbols: list[str], strategy_factory: Callable, costs: CostModel,
                 risk: RiskManager, capital: float, store, interval: str = "D",
                 verbose: bool = True):
        self.portfolio = Portfolio(starting_cash=capital)
        self.risk = risk
        self.broker = PaperBroker(self.portfolio, costs, risk, on_fill=self._on_fill)
        self.strategies = {s: strategy_factory() for s in symbols}
        self.store = store
        self.verbose = verbose
        self.agg = BarAggregator(interval, on_bar=self._on_bar, archive=self._archive)
        self._last_day = None
        self.fills: list[dict] = []

    # Feed entry point.
    def on_tick(self, tick: Tick) -> None:
        self.portfolio.mark(tick.symbol, tick.price)
        self.agg.feed_tick(tick)

    def _on_bar(self, bar: Bar) -> None:
        day = bar.date.date() if hasattr(bar.date, "date") else bar.date
        if day != self._last_day:
            self.risk.new_day(self.portfolio.equity(), day)
            self._last_day = day

        self.portfolio.mark(bar.symbol, bar.close)

        # Intraday square-off: flatten before close, skip new entries.
        if self.risk.must_square_off(bar.date) if hasattr(bar.date, "time") else False:
            if self.portfolio.position(bar.symbol).quantity > 0:
                self.broker.force_exit(bar.symbol, bar.close, bar.date)
            return

        # Daily-loss circuit breaker.
        if self.risk.check_daily_loss(self.portfolio):
            return

        signal = self.strategies[bar.symbol].on_bar(bar)
        if signal.action in (Action.BUY, Action.SELL):
            self.broker.handle(bar.symbol, signal, bar.close, bar.date)

        if self.store:
            self.store.save_equity(bar.date, self.portfolio.equity())

    def _archive(self, bar: Bar) -> None:
        if self.store:
            self.store.save_bar(bar)

    def _on_fill(self, rec: dict) -> None:
        self.fills.append(rec)
        if self.store:
            self.store.save_fill(rec)
        if self.verbose:
            pnl = f"  pnl={rec['pnl']:+,.0f}" if rec.get("pnl") is not None else ""
            print(f"  {rec['ts']}  {rec['side']:<4} {rec['symbol']:<10} "
                  f"{rec['qty']:>4} @ {rec['price']:>8.2f}{pnl}   [{rec['reason']}]")

    def finish(self) -> None:
        self.agg.flush()

    def summary(self) -> dict:
        return {
            "starting_cash": self.portfolio.starting_cash,
            "equity": round(self.portfolio.equity(), 2),
            "realized_pnl": round(self.portfolio.realized_pnl, 2),
            "unrealized_pnl": round(self.portfolio.unrealized_pnl(), 2),
            "fills": len(self.fills),
            "open_positions": {s: p.quantity for s, p in self.portfolio.positions.items() if p.quantity},
        }
