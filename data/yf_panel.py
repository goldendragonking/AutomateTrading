"""
yfinance → price *panel* loader for cross-sectional alphas.

A cross-sectional alpha needs a whole basket of stocks aligned on the same dates.
This downloads daily OHLCV (split/dividend ADJUSTED) plus raw dividend amounts for a
universe of NSE stocks and hands back the dict-of-panels the alpha operators expect:

    {open, high, low, close, volume, returns, dividend}     # each: dates × stocks

plus a {symbol: sector} map used as the `market` group, and a little meta dict.

NSE tickers carry a `.NS` suffix on yfinance (RELIANCE → RELIANCE.NS). We use
auto_adjust=True so corporate actions (splits/bonuses) are already handled — that is
why we can safely include names the hand-curated config/watchlist.txt left out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

# Nifty-50-ish universe with its `market` sector (the group for group_backfill).
NIFTY50: dict[str, str] = {
    "RELIANCE": "Energy", "ONGC": "Energy", "BPCL": "Energy",
    "NTPC": "Power", "POWERGRID": "Power",
    "COALINDIA": "Metals", "JSWSTEEL": "Metals", "TATASTEEL": "Metals", "HINDALCO": "Metals",
    "TCS": "IT", "INFY": "IT", "HCLTECH": "IT", "TECHM": "IT", "WIPRO": "IT", "LTIM": "IT",
    "HDFCBANK": "Banking", "ICICIBANK": "Banking", "SBIN": "Banking", "AXISBANK": "Banking",
    "KOTAKBANK": "Banking", "INDUSINDBK": "Banking",
    "BAJFINANCE": "Financials", "BAJAJFINSV": "Financials", "SHRIRAMFIN": "Financials",
    "HDFCLIFE": "Insurance", "SBILIFE": "Insurance",
    "MARUTI": "Auto", "M&M": "Auto", "BAJAJ-AUTO": "Auto", "EICHERMOT": "Auto",
    "HEROMOTOCO": "Auto", "TATAMOTORS": "Auto",
    "HINDUNILVR": "FMCG", "ITC": "FMCG", "NESTLEIND": "FMCG", "BRITANNIA": "FMCG", "TATACONSUM": "FMCG",
    "SUNPHARMA": "Pharma", "CIPLA": "Pharma", "DRREDDY": "Pharma", "DIVISLAB": "Pharma",
    "APOLLOHOSP": "Healthcare",
    "LT": "Infrastructure", "ULTRACEMCO": "Cement", "GRASIM": "Cement",
    "BHARTIARTL": "Telecom", "TITAN": "Consumer", "ASIANPAINT": "Consumer",
    "ADANIENT": "Conglomerate", "ADANIPORTS": "Infrastructure",
}

_FIELD_MAP = {  # yfinance column → our panel key
    "Open": "open", "High": "high", "Low": "low",
    "Close": "close", "Volume": "volume", "Dividends": "dividend",
}


def _yf_ticker(symbol: str) -> str:
    """NSE trading symbol → yfinance ticker (RELIANCE → RELIANCE.NS)."""
    s = symbol.strip().upper()
    return s if s.endswith(".NS") else f"{s}.NS"


def load_panel(
    symbols: list[str] | None = None,
    years: int = 5,
    sector_map: dict[str, str] | None = None,
    min_obs: int = 260,
    use_cache: bool = True,
    refresh: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, str], dict]:
    """
    Download `years` of daily data for `symbols` (default: the Nifty-50 universe) and
    return (panel, sectors, meta). Stocks with fewer than `min_obs` valid closes are
    dropped (and reported in meta['dropped']) so a half-listed name can't poison the
    cross-section. Results are cached to output/cache/ so re-runs are instant; pass
    refresh=True to force a fresh download.
    """
    import hashlib
    import pickle
    from pathlib import Path

    universe = list(symbols) if symbols else list(NIFTY50.keys())
    sectors = dict(sector_map) if sector_map else {s: NIFTY50.get(s, "Other") for s in universe}

    cache_dir = Path(__file__).resolve().parents[1] / "output" / "cache"
    key = hashlib.md5((",".join(sorted(universe)) + f"|{years}y").encode()).hexdigest()[:10]
    cache_file = cache_dir / f"panel_{years}y_{key}.pkl"
    if use_cache and not refresh and cache_file.exists():
        try:
            with open(cache_file, "rb") as fh:
                obj = pickle.load(fh)
            obj[2]["cached"] = True
            return obj
        except Exception:
            pass   # corrupt/old cache → just re-download

    tickers = {s: _yf_ticker(s) for s in universe}

    raw = yf.download(
        list(tickers.values()), period=f"{int(years)}y", interval="1d",
        group_by="ticker", auto_adjust=True, actions=True, progress=False, threads=True,
    )
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned no data — check the network or the symbols.")

    # Pull each field out into a {symbol: Series} dict, then assemble dates×stocks panels.
    columns: dict[str, dict[str, pd.Series]] = {dst: {} for dst in _FIELD_MAP.values()}
    for sym in universe:
        tk = tickers[sym]
        try:
            sub = raw[tk] if raw.columns.nlevels > 1 else raw
        except KeyError:
            continue
        if sub is None or sub.dropna(how="all").empty:
            continue
        for src, dst in _FIELD_MAP.items():
            if src in sub.columns:
                columns[dst][sym] = sub[src]

    panel = {dst: pd.DataFrame(cols).sort_index() for dst, cols in columns.items()}

    # Keep only names with enough history; align every field to that survivor set.
    close = panel["close"]
    good = [c for c in close.columns if close[c].notna().sum() >= min_obs]
    dropped = [s for s in universe if s not in good]
    for dst in panel:
        panel[dst] = panel[dst].reindex(columns=good)

    panel["returns"] = panel["close"].pct_change()
    panel["dividend"] = panel["dividend"].reindex(columns=good).fillna(0.0)

    sectors = {s: sectors.get(s, "Other") for s in good}
    idx = panel["close"].index
    meta = {
        "universe": good,
        "dropped": dropped,
        "start": (idx.min().date().isoformat() if len(idx) else None),
        "end": (idx.max().date().isoformat() if len(idx) else None),
        "n_days": int(len(idx)),
        "n_stocks": len(good),
        "sectors": sorted(set(sectors.values())),
        "cached": False,
    }

    result = (panel, sectors, meta)
    if use_cache:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            with open(cache_file, "wb") as fh:
                pickle.dump(result, fh)
        except Exception:
            pass
    return result
