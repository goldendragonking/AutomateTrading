"""
Fetches free daily (End-Of-Day) historical data for NSE stocks.

Source: jugaad-data, which pulls straight from NSE for free. This is what
powers the 5-year backtest (Sharekhan only gives 7 days of intraday history,
so we don't use it here).

Each bar (row) has: date, open, high, low, close, volume.
"""
from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path
import pandas as pd

from . import store

# jugaad-data caches downloads, but its cache-dir creation is buggy on Windows
# (it calls os.makedirs without exist_ok). We redirect its cache into our own
# project folder and pre-create it, sidestepping the bug entirely.
_JCACHE = Path(__file__).resolve().parents[2] / "storage" / ".jugaad_cache"
os.environ.setdefault("J_CACHE_DIR", str(_JCACHE))
(_JCACHE / "nsehistory-stock").mkdir(parents=True, exist_ok=True)


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce jugaad-data's wide output to a clean, consistent set of columns."""
    rename = {
        "DATE": "date", "OPEN": "open", "HIGH": "high",
        "LOW": "low", "CLOSE": "close", "VOLUME": "volume",
    }
    df = df.rename(columns=rename)
    keep = ["date", "open", "high", "low", "close", "volume"]
    df = df[[c for c in keep if c in df.columns]].copy()
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def fetch(symbol: str, years: int = 5, force_refresh: bool = False) -> pd.DataFrame:
    """
    Return `years` of daily bars for `symbol`.

    Uses the local cache if available; otherwise downloads from NSE and caches it.
    """
    symbol = symbol.upper()
    to_date = date.today()
    from_date = to_date - timedelta(days=365 * years + 5)

    # Use the cache ONLY if it already reaches back to (about) the requested start.
    # Otherwise a smaller earlier fetch would shortchange a larger request.
    if not force_refresh and store.has(symbol):
        cached = store.load(symbol)
        if cached is not None and not cached.empty:
            cached_min = pd.Timestamp(cached["date"].min()).date()
            if cached_min <= from_date + timedelta(days=7):
                want = cached[cached["date"] >= pd.Timestamp(from_date)]
                return want.reset_index(drop=True)
            # Cache is too short for this request — fall through and re-fetch.

    # Lazy import so the rest of the platform doesn't hard-depend on jugaad-data.
    import warnings
    from jugaad_data.nse import stock_df

    # jugaad-data emits a noisy numpy timezone UserWarning on every call; mute it.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = stock_df(symbol=symbol, from_date=from_date, to_date=to_date, series="EQ")
    if raw is None or len(raw) == 0:
        raise ValueError(f"No data returned for '{symbol}'. Check the NSE symbol.")

    df = _normalize(raw)
    store.save(symbol, df)          # merges with any existing cache
    return df
