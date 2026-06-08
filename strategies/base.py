"""
The template every strategy follows.

A strategy looks at market data and returns a Signal: BUY, SELL, or HOLD.
Write your own by copying strategies/examples/ and overriding on_bar().

The SAME strategy object is reused by both the backtest (fed historical bars)
and the live paper-trading engine (fed live bars) — write once, test both ways.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Action(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass
class Signal:
    action: Action
    reason: str = ""          # human-readable explanation, shown in logs/dashboard
    quantity: int | None = None  # None = let the engine size the position


@dataclass
class Bar:
    """One candle of price data (daily in backtest, or aggregated intraday live)."""
    date: object
    open: float
    high: float
    low: float
    close: float
    volume: float
    symbol: str


HOLD = Signal(Action.HOLD)


class Strategy:
    """Base class. Subclass it and implement on_bar()."""

    name: str = "unnamed"

    def reset(self) -> None:
        """Called once before each symbol's run. Clear any internal state here."""

    def on_bar(self, bar: Bar) -> Signal:
        """Called for every bar. Return a Signal. Default: do nothing."""
        return HOLD

    def on_tick(self, tick) -> Signal:  # used later by live paper-trading
        """Called for every live tick (live mode only). Default: do nothing."""
        return HOLD
