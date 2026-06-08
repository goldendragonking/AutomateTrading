"""
Local archive for historical daily data.

Why this exists: fetching from the internet is slow and rate-limited. So we
download once, save to fast Parquet files on disk, and reuse them on every
backtest. Re-fetching only happens if data is missing or you force a refresh.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

# All cached data lives here: storage/historical/<SYMBOL>.parquet
_ARCHIVE_DIR = Path(__file__).resolve().parents[2] / "storage" / "historical"


def _path_for(symbol: str) -> Path:
    return _ARCHIVE_DIR / f"{symbol.upper()}.parquet"


def has(symbol: str) -> bool:
    """True if we already have this symbol cached on disk."""
    return _path_for(symbol).exists()


def load(symbol: str) -> pd.DataFrame | None:
    """Load cached daily bars for a symbol, or None if not cached."""
    path = _path_for(symbol)
    if not path.exists():
        return None
    return pd.read_parquet(path)


def save(symbol: str, df: pd.DataFrame) -> None:
    """Save daily bars for a symbol, merging with anything already cached."""
    _ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    existing = load(symbol)
    if existing is not None and not existing.empty:
        df = (
            pd.concat([existing, df])
            .drop_duplicates(subset="date")
            .sort_values("date")
            .reset_index(drop=True)
        )
    df.to_parquet(_path_for(symbol), index=False)
