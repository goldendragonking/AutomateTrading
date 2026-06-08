"""
Turns a stream of ticks into candles (bars).

Strategies think in bars (on_bar), so this collects ticks into time buckets and
fires a completed Bar the moment a new bucket starts. Supports daily buckets
('D') for the simulated/daily feed and minute buckets ('1min', '5min', ...) for
live intraday data.

It also hands every completed bar to an optional `archive` callback — that's how
you build your own intraday history over time (the missing piece Sharekhan's
7-day limit can't give you).
"""
from __future__ import annotations

from datetime import datetime
from typing import Callable

from strategies.base import Bar
from data.feed import Tick


def _bucket_key(ts: datetime, interval: str):
    if interval.upper() == "D":
        return ts.date()
    minutes = int(interval.replace("min", "").replace("m", ""))
    floored = ts.replace(second=0, microsecond=0)
    floored = floored.replace(minute=(floored.minute // minutes) * minutes)
    return floored


class BarAggregator:
    def __init__(self, interval: str = "D", on_bar: Callable[[Bar], None] | None = None,
                 archive: Callable[[Bar], None] | None = None):
        self.interval = interval
        self._on_bar = on_bar
        self._archive = archive
        self._open_bars: dict[str, dict] = {}   # symbol -> partial bar
        self._keys: dict[str, object] = {}       # symbol -> current bucket key

    def feed_tick(self, tick: Tick) -> None:
        key = _bucket_key(tick.timestamp, self.interval)
        prev_key = self._keys.get(tick.symbol)

        # New bucket for this symbol -> the previous bar is complete.
        if prev_key is not None and key != prev_key:
            self._close(tick.symbol)

        b = self._open_bars.get(tick.symbol)
        if b is None or key != prev_key:
            self._open_bars[tick.symbol] = {
                "date": tick.timestamp, "open": tick.price, "high": tick.price,
                "low": tick.price, "close": tick.price, "volume": tick.volume,
            }
            self._keys[tick.symbol] = key
        else:
            b["high"] = max(b["high"], tick.price)
            b["low"] = min(b["low"], tick.price)
            b["close"] = tick.price
            b["volume"] += tick.volume

    def _close(self, symbol: str) -> None:
        b = self._open_bars.pop(symbol, None)
        if b is None:
            return
        bar = Bar(date=b["date"], open=b["open"], high=b["high"], low=b["low"],
                  close=b["close"], volume=b["volume"], symbol=symbol)
        if self._archive:
            self._archive(bar)
        if self._on_bar:
            self._on_bar(bar)

    def flush(self) -> None:
        """Close any still-open bars (call at end of session / end of replay)."""
        for symbol in list(self._open_bars.keys()):
            self._close(symbol)
