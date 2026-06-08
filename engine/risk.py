"""
Risk rules for the paper-trading engine.

Even in simulation we enforce sane limits — partly to test the rules themselves,
partly so paper results reflect how you'd actually trade.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time


@dataclass
class RiskManager:
    capital_per_trade: float          # rupees to deploy per new position
    max_open_positions: int = 5       # cap on simultaneous holdings
    daily_loss_limit: float = 0.0     # 0 = disabled; else stop trading after this loss
    square_off: time = time(15, 20)   # intraday auto-exit time (MIS)
    intraday: bool = False            # if True, force flat after square_off

    _day_start_equity: float = 0.0
    _current_day = None
    _halted: bool = False

    def new_day(self, equity: float, day) -> None:
        self._day_start_equity = equity
        self._current_day = day
        self._halted = False

    def can_open(self, portfolio, ts: datetime) -> bool:
        if self._halted:
            return False
        if self.intraday and ts.time() >= self.square_off:
            return False  # don't open new intraday trades near close
        open_count = sum(1 for p in portfolio.positions.values() if p.quantity > 0)
        return open_count < self.max_open_positions

    def check_daily_loss(self, portfolio) -> bool:
        """Returns True and halts if the daily loss limit is breached."""
        if self.daily_loss_limit <= 0:
            return False
        loss = self._day_start_equity - portfolio.equity()
        if loss >= self.daily_loss_limit:
            self._halted = True
        return self._halted

    def must_square_off(self, ts: datetime) -> bool:
        return self.intraday and ts.time() >= self.square_off

    @property
    def halted(self) -> bool:
        return self._halted
