"""
Market-data feeds.

Everything downstream (bar aggregation, strategy, paper broker) consumes a
stream of normalized `Tick`s and doesn't care where they came from. That lets us
swap data sources freely:

  • SimulatedFeed    — replays historical bars as ticks. Needs NO credentials and
                       NO market hours, so the whole live pipeline is testable now.
  • SharekhanLiveFeed — real-time ticks from the Sharekhan WebSocket.

Both call the same `on_tick(callback)` you register.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable


@dataclass
class Tick:
    symbol: str
    timestamp: datetime
    price: float
    volume: float = 0.0


class Feed:
    """Base feed. Register callbacks with on_tick(); subclasses call _emit()."""

    def __init__(self) -> None:
        self._subscribers: list[Callable[[Tick], None]] = []

    def on_tick(self, callback: Callable[[Tick], None]) -> None:
        self._subscribers.append(callback)

    def _emit(self, tick: Tick) -> None:
        for cb in self._subscribers:
            cb(tick)

    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        pass


class SimulatedFeed(Feed):
    """
    Replays historical daily bars as a fast tick stream — one tick per bar, using
    each bar's close and date. Drives the exact same live code path as real data,
    so you can validate the engine end-to-end offline.
    """

    def __init__(self, symbols: list[str], years: int = 2):
        super().__init__()
        self.symbols = symbols
        self.years = years

    def start(self) -> None:
        from data.historical import eod_fetcher

        # Interleave symbols by date so the portfolio sees them "simultaneously".
        streams = {}
        for sym in self.symbols:
            try:
                df = eod_fetcher.fetch(sym, years=self.years)
                streams[sym] = df.to_dict("records")
            except Exception as e:
                print(f"  [sim] skipping {sym}: {e}")

        # Emit chronologically across all symbols.
        rows = []
        for sym, recs in streams.items():
            for r in recs:
                rows.append((r["date"], sym, float(r["close"]), float(r.get("volume", 0))))
        rows.sort(key=lambda x: x[0])

        for ts, sym, price, vol in rows:
            self._emit(Tick(symbol=sym, timestamp=_as_dt(ts), price=price, volume=vol))


class SharekhanLiveFeed(Feed):
    """
    Real-time ticks from the Sharekhan WebSocket (shareconnect SDK).

    Requires a valid access_token (see data/client.py for the login flow).
    Reads ONLY — it never sends an order. The exact raw tick payload from
    Sharekhan isn't fully documented, so _parse() is defensive; adjust the field
    names once you see a real message printed in the logs.
    """

    def __init__(self, access_token: str, subscriptions: list[dict]):
        super().__init__()
        self.access_token = access_token
        self.subscriptions = subscriptions  # list of {"exchange":..,"scrip":..,"symbol":..}
        self._ws = None

    def start(self) -> None:
        from SharekhanApi.sharekhanWebsocket import SharekhanWebSocket  # type: ignore

        sws = SharekhanWebSocket(self.access_token)
        self._ws = sws

        def on_open(wsapp):
            # Subscribe to the live feed, then request each scrip.
            sws.subscribe({"action": "subscribe", "key": ["feed"], "value": [""]})
            for s in self.subscriptions:
                sws.fetchData({"action": "feed", "key": ["ltp"], "value": [s["scrip"]]})

        def on_data(wsapp, message):
            tick = self._parse(message)
            if tick is not None:
                self._emit(tick)

        def on_error(wsapp, error):
            print(f"  [live] websocket error: {error}")

        def on_close(wsapp):
            print("  [live] websocket closed")

        sws.on_open = on_open
        sws.on_data = on_data
        sws.on_error = on_error
        sws.on_close = on_close
        sws.connect()

    def stop(self) -> None:
        if self._ws is not None:
            try:
                self._ws.close_connection()
            except Exception:
                pass

    def _parse(self, message) -> Tick | None:
        """Best-effort normalization of a raw Sharekhan tick into our Tick."""
        try:
            data = message
            if isinstance(message, (list, tuple)) and message:
                data = message[0]
            if not isinstance(data, dict):
                return None
            scrip = str(data.get("scrip") or data.get("token") or data.get("symbol") or "")
            ltp = data.get("ltp") or data.get("lastTradedPrice") or data.get("price")
            if ltp is None:
                return None
            symbol = next((s["symbol"] for s in self.subscriptions if str(s["scrip"]) == scrip), scrip)
            return Tick(symbol=symbol, timestamp=datetime.now(), price=float(ltp),
                        volume=float(data.get("volume", 0) or 0))
        except Exception:
            return None


def _as_dt(ts) -> datetime:
    if isinstance(ts, datetime):
        return ts
    try:
        import pandas as pd
        return pd.Timestamp(ts).to_pydatetime()
    except Exception:
        return datetime.now()
