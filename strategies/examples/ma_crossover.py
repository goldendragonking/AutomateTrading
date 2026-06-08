"""
Example strategy: Moving-Average Crossover.

The idea (a classic trend-follower):
  - Track a FAST average and a SLOW average of the closing price.
  - When the fast average crosses ABOVE the slow one -> uptrend starting -> BUY.
  - When the fast average crosses BELOW the slow one -> downtrend starting -> SELL.

It's simple on purpose — a starting point to copy and modify. Whether it's
actually profitable after costs is exactly what the backtest will tell you.
"""
from __future__ import annotations

from collections import deque

from strategies.base import Strategy, Signal, Action, Bar, HOLD


class MACrossover(Strategy):
    name = "ma_crossover"

    def __init__(self, fast: int = 20, slow: int = 50):
        assert fast < slow, "fast window must be shorter than slow window"
        self.fast = fast
        self.slow = slow
        self.reset()

    def reset(self) -> None:
        self._closes = deque(maxlen=self.slow)
        self._prev_fast = None
        self._prev_slow = None

    def on_bar(self, bar: Bar) -> Signal:
        self._closes.append(bar.close)

        # Not enough history yet to compute the slow average.
        if len(self._closes) < self.slow:
            return HOLD

        closes = list(self._closes)
        fast_ma = sum(closes[-self.fast:]) / self.fast
        slow_ma = sum(closes) / self.slow

        signal = HOLD
        if self._prev_fast is not None:
            crossed_up = self._prev_fast <= self._prev_slow and fast_ma > slow_ma
            crossed_down = self._prev_fast >= self._prev_slow and fast_ma < slow_ma
            if crossed_up:
                signal = Signal(Action.BUY, f"fast MA({self.fast}) crossed above slow MA({self.slow})")
            elif crossed_down:
                signal = Signal(Action.SELL, f"fast MA({self.fast}) crossed below slow MA({self.slow})")

        self._prev_fast, self._prev_slow = fast_ma, slow_ma
        return signal
