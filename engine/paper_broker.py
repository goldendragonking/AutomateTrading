"""
The paper broker — simulates order execution. NEVER places a real order.

It receives a strategy Signal plus the current price, applies slippage and the
same realistic cost model the backtester uses, and updates the virtual Portfolio.

  >>> There is deliberately NO import of SharekhanConnect.placeOrder here. <<<
  Going live would mean adding a separate, explicit module. It does not exist.
"""
from __future__ import annotations

from datetime import datetime
from typing import Callable

from strategies.base import Signal, Action
from backtest.costs import CostModel
from engine.portfolio import Portfolio
from engine.risk import RiskManager


class PaperBroker:
    def __init__(self, portfolio: Portfolio, costs: CostModel, risk: RiskManager,
                 on_fill: Callable[[dict], None] | None = None):
        self.portfolio = portfolio
        self.costs = costs
        self.risk = risk
        self._on_fill = on_fill   # callback for logging/storage/dashboard

    def handle(self, symbol: str, signal: Signal, price: float, ts: datetime) -> None:
        if signal.action == Action.BUY:
            self._try_buy(symbol, signal, price, ts)
        elif signal.action == Action.SELL:
            self._try_sell(symbol, signal, price, ts, reason=signal.reason)

    def _try_buy(self, symbol: str, signal: Signal, price: float, ts: datetime) -> None:
        pos = self.portfolio.position(symbol)
        if pos.quantity > 0:
            return  # already long; this engine is long-only / one position per symbol
        if not self.risk.can_open(self.portfolio, ts):
            return

        fill = self.costs.fill_price(price, is_buy=True)
        budget = min(self.risk.capital_per_trade, self.portfolio.cash)
        qty = int(budget // (fill * 1.001))
        if qty <= 0:
            return
        charge = self.costs.charges(fill, qty, is_sell=False)
        self.portfolio.buy(symbol, qty, fill, charge)
        self._fill("BUY", symbol, qty, fill, ts, signal.reason)

    def _try_sell(self, symbol: str, signal: Signal, price: float, ts: datetime, reason: str) -> None:
        pos = self.portfolio.position(symbol)
        if pos.quantity <= 0:
            return  # nothing to sell (no shorting in this engine)

        qty = pos.quantity
        fill = self.costs.fill_price(price, is_buy=False)
        charge = self.costs.charges(fill, qty, is_sell=True)
        pnl = self.portfolio.sell(symbol, qty, fill, charge)
        self._fill("SELL", symbol, qty, fill, ts, reason, pnl=pnl)

    def force_exit(self, symbol: str, price: float, ts: datetime) -> None:
        """Used by the square-off rule to flatten an intraday position."""
        self._try_sell(symbol, Signal(Action.SELL, "square-off"), price, ts, reason="square-off")

    def _fill(self, side, symbol, qty, price, ts, reason, pnl=None) -> None:
        record = {"ts": ts, "side": side, "symbol": symbol, "qty": qty,
                  "price": round(price, 2), "reason": reason, "pnl": pnl,
                  "equity": round(self.portfolio.equity(), 2)}
        if self._on_fill:
            self._on_fill(record)
