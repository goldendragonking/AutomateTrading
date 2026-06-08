"""
SQLite storage for the live paper-trading run.

Persists ticks, completed bars, and simulated fills so you can review a session
afterwards and so the dashboard can read live state. One file: storage/paper.db.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

_DB_PATH = Path(__file__).resolve().parent / "paper.db"


class Store:
    def __init__(self, path: Path | str = _DB_PATH):
        self.conn = sqlite3.connect(str(path))
        self._init()

    def _init(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS bars (
                symbol TEXT, ts TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL
            );
            CREATE TABLE IF NOT EXISTS fills (
                ts TEXT, side TEXT, symbol TEXT, qty INTEGER, price REAL,
                reason TEXT, pnl REAL, equity REAL
            );
            CREATE TABLE IF NOT EXISTS equity (ts TEXT, value REAL);
            """
        )
        self.conn.commit()

    def save_bar(self, bar) -> None:
        self.conn.execute(
            "INSERT INTO bars VALUES (?,?,?,?,?,?,?)",
            (bar.symbol, str(bar.date), bar.open, bar.high, bar.low, bar.close, bar.volume),
        )
        self.conn.commit()

    def save_fill(self, rec: dict) -> None:
        self.conn.execute(
            "INSERT INTO fills VALUES (?,?,?,?,?,?,?,?)",
            (str(rec["ts"]), rec["side"], rec["symbol"], rec["qty"], rec["price"],
             rec.get("reason", ""), rec.get("pnl"), rec.get("equity")),
        )
        self.conn.commit()

    def save_equity(self, ts, value: float) -> None:
        self.conn.execute("INSERT INTO equity VALUES (?,?)", (str(ts), value))
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


# ── Read-only helpers (used by the dashboard) ───────────────────────────────────

def db_path() -> Path:
    return _DB_PATH


def has_data(path: Path | str = _DB_PATH) -> bool:
    p = Path(path)
    if not p.exists():
        return False
    try:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        n = conn.execute("SELECT COUNT(*) FROM fills").fetchone()[0]
        conn.close()
        return n >= 0
    except Exception:
        return False


def _read(query: str, path: Path | str = _DB_PATH):
    import pandas as pd
    conn = sqlite3.connect(f"file:{Path(path)}?mode=ro", uri=True)
    try:
        return pd.read_sql_query(query, conn)
    finally:
        conn.close()


def read_equity(path: Path | str = _DB_PATH):
    return _read("SELECT ts, value FROM equity ORDER BY ts", path)


def read_fills(path: Path | str = _DB_PATH):
    return _read("SELECT ts, side, symbol, qty, price, reason, pnl, equity FROM fills ORDER BY ts", path)


def live_summary(path: Path | str = _DB_PATH) -> dict:
    """Current snapshot derived from the stored fills + equity curve."""
    fills = read_fills(path)
    equity = read_equity(path)

    realized = float(fills["pnl"].dropna().sum()) if not fills.empty else 0.0
    last_equity = float(equity["value"].iloc[-1]) if not equity.empty else 0.0

    # Net open position per symbol: BUY adds, SELL removes.
    positions: dict[str, int] = {}
    for r in fills.itertuples(index=False):
        delta = r.qty if r.side == "BUY" else -r.qty
        positions[r.symbol] = positions.get(r.symbol, 0) + delta
    open_positions = {s: q for s, q in positions.items() if q != 0}

    return {
        "fills": int(len(fills)),
        "realized_pnl": round(realized, 2),
        "last_equity": round(last_equity, 2),
        "open_positions": open_positions,
    }
