"""
Cross-sectional alpha backtester — the piece backtest/engine.py doesn't do.

engine.py replays ONE stock at a time as discrete buy/sell trades. A cross-sectional
alpha is a different animal: each day it emits a *weight* for every stock at once
(positive = long, negative = short) and you hold that whole long/short book. This
engine turns an alpha panel (dates × stocks) into a daily-rebalanced portfolio and
scores it honestly:

  • Causal      — today's weights earn TOMORROW's return (w.shift(1)), no look-ahead.
  • Net of cost — turnover is charged through the same Indian CostModel (backtest/
                  costs.py) the rest of the platform uses (STT, exchange, GST, slippage).
  • Honest      — it reports how OFTEN the book is actually live (active-days %) and
                  its gross/net exposure, so a strategy that mostly sits flat (like the
                  Margrabe jump alpha) can't masquerade as fully invested.

Weights are used as-is (variable gross, ≈0 on flat days); we deliberately do NOT
renormalise to a constant book size, because dividing a near-zero alpha row by its
tiny gross would blow numerical dust up into a full book of noise.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backtest.costs import CostModel, Product
from backtest.metrics import summarize_equity
from strategies import alpha_ops as op

_PERIODS_PER_YEAR = 252


@dataclass
class AlphaResult:
    equity: pd.Series              # portfolio value per day (Rs), from the first live day
    net_returns: pd.Series         # net daily return (after costs)
    gross_returns: pd.Series       # before costs
    drawdown: pd.Series            # equity / running-peak - 1
    weights: pd.DataFrame          # the book held each day
    turnover: pd.Series            # fraction of book traded each day
    gross_exposure: pd.Series      # sum |w|
    net_exposure: pd.Series        # sum w
    contributions: pd.Series       # gross P&L attributed to each stock (Rs)
    book: pd.DataFrame             # latest day's positions (symbol, weight, sector)
    metrics: dict
    diagnostics: dict
    meta: dict = field(default_factory=dict)


def _per_rupee_cost(costs: CostModel, is_sell: bool) -> float:
    """
    Charge on Rs 1 of turnover for one leg, from the Indian CostModel + slippage.
    (For DELIVERY every charge is proportional, so this is exact; for INTRADAY the
    flat-brokerage floor is ignored — fine at realistic notionals.)
    """
    return costs.charges(price=1.0, qty=1.0, is_sell=is_sell) + costs.slippage_pct


def run_alpha_backtest(
    alpha: pd.DataFrame,
    panel: dict[str, pd.DataFrame],
    *,
    costs: CostModel | None = None,
    capital: float = 1_000_000.0,
    neutralization: str = "market",      # "market" | "sector" | "none"
    sectors: dict[str, str] | None = None,
    max_gross: float | None = None,      # cap on sum|w| (None = leave the alpha's own scale)
    book_size: float | None = None,      # sizing overlay: deploy this gross on signal days (None = faithful)
) -> AlphaResult:
    """Run the alpha as a daily long/short book and score it. See module docstring."""
    costs = costs or CostModel(product=Product.DELIVERY)
    close = panel["close"]
    idx, cols = close.index, close.columns
    rets = panel["returns"].reindex(index=idx, columns=cols)

    # 1. alpha → book weights -------------------------------------------------------
    w = alpha.reindex(index=idx, columns=cols).replace([np.inf, -np.inf], np.nan)
    if neutralization == "market":
        w = op.neutralize(w)                       # demean each day → dollar-neutral
    elif neutralization == "sector":
        w = op.neutralize(w, sectors)              # demean within each sector
    # A NaN weight (warmup, or a name not yet traded) MUST mean a flat 0 position —
    # otherwise |w_t - w_{t-1}| across a NaN→number edge poisons turnover → costs.
    w = w.fillna(0.0)

    if book_size:                                  # sizing overlay (off by default): deploy a fixed
        g = w.abs().sum(axis=1)                    # gross on genuine-signal days, flatten decay-tail dust
        live = g[g > 0]
        floor = max(0.1 * float(live.median()), 1e-6) if len(live) else 0.0
        scaler = pd.Series(0.0, index=w.index)
        keep = g >= floor
        scaler[keep] = book_size / g[keep]
        w = w.mul(scaler, axis=0)

    if max_gross:                                  # optional gross-exposure ceiling
        gross = w.abs().sum(axis=1)
        scaler = (max_gross / gross.replace(0, np.nan)).clip(upper=1.0).fillna(1.0)
        w = w.mul(scaler, axis=0)

    # 2. causal P&L: yesterday's book earns today's return --------------------------
    held = w.shift(1)
    pnl_by_stock = held * rets
    gross_ret = pnl_by_stock.sum(axis=1)

    # 3. costs from turnover (buy and sell legs priced separately) ------------------
    dw = (w - w.shift(1))
    dw.iloc[0] = w.iloc[0]                          # day 1: establishing the book is all "trade"
    buy_rate = _per_rupee_cost(costs, is_sell=False)
    sell_rate = _per_rupee_cost(costs, is_sell=True)
    cost = dw.clip(lower=0).sum(axis=1) * buy_rate + (-dw.clip(upper=0)).sum(axis=1) * sell_rate
    turnover = dw.abs().sum(axis=1)

    net_ret = (gross_ret - cost).fillna(0.0)
    gross_exposure = w.abs().sum(axis=1)
    net_exposure = w.sum(axis=1)

    # 4. restrict scoring to the live window (after the ~250+120 warmup) ------------
    valid = alpha.reindex(index=idx).notna().any(axis=1)
    live_start = valid.idxmax() if bool(valid.any()) else idx[0]
    sl = slice(live_start, None)

    net_live = net_ret.loc[sl]
    gross_live = gross_ret.loc[sl].fillna(0.0)
    turn_live = turnover.loc[sl]
    equity = capital * (1.0 + net_live).cumprod()
    drawdown = equity / equity.cummax() - 1.0

    # 5. metrics (headline reused from backtest/metrics.py, plus alpha-specifics) ---
    rs_turnover_total = float((turn_live * capital).sum())
    m = summarize_equity(equity.tolist(), capital, rs_turnover_total)

    active = gross_exposure.loc[sl] > 1e-9
    traded = net_live[active.values] if active.any() else net_live.iloc[0:0]
    downside = net_live[net_live < 0]
    ann = _PERIODS_PER_YEAR
    ann_vol = float(net_live.std() * np.sqrt(ann)) if net_live.std() > 0 else 0.0
    sortino = (float(net_live.mean() / downside.std() * np.sqrt(ann))
               if len(downside) > 1 and downside.std() > 0 else 0.0)
    cagr = m.get("cagr_pct", 0.0) / 100.0
    max_dd = m.get("max_drawdown_pct", 0.0) / 100.0
    calmar = (cagr / max_dd) if max_dd > 0 else 0.0

    m.update({
        "ann_vol_pct": round(ann_vol * 100, 2),
        "sortino": round(sortino, 2),
        "calmar": round(calmar, 2),
        "hit_rate_pct": round(float((traded > 0).mean()) * 100, 1) if len(traded) else 0.0,
        "active_days_pct": round(float(active.mean()) * 100, 1),
        "avg_gross_exposure": round(float(gross_exposure.loc[sl].mean()), 3),
        "avg_net_exposure": round(float(net_exposure.loc[sl].mean()), 4),
        "avg_daily_turnover": round(float(turn_live.mean()), 4),
        "ann_turnover_x": round(float(turn_live.mean()) * ann, 1),
        "best_day_pct": round(float(net_live.max()) * 100, 2) if len(net_live) else 0.0,
        "worst_day_pct": round(float(net_live.min()) * 100, 2) if len(net_live) else 0.0,
        "live_days": int(len(net_live)),
    })

    # 6. attribution + latest book --------------------------------------------------
    contributions = (pnl_by_stock.loc[sl].sum(axis=0) * capital).sort_values(ascending=False)
    last = w.loc[sl].iloc[-1] if len(w.loc[sl]) else w.iloc[-1]
    book = (pd.DataFrame({"weight": last})
            .assign(sector=[(sectors or {}).get(s, "Other") for s in last.index])
            .query("weight != 0")
            .sort_values("weight", ascending=False))

    diagnostics = {
        "neutralization": neutralization,
        "product": costs.product.value if isinstance(costs.product, Product) else str(costs.product),
        "buy_cost_bps": round(buy_rate * 1e4, 2),
        "sell_cost_bps": round(sell_rate * 1e4, 2),
        "live_start": str(pd.Timestamp(live_start).date()),
        "warmup_days": int(idx.get_loc(live_start)) if live_start in idx else 0,
        "ever_active": bool(active.any()),
    }

    return AlphaResult(
        equity=equity, net_returns=net_live, gross_returns=gross_live, drawdown=drawdown,
        weights=w.loc[sl], turnover=turn_live,
        gross_exposure=gross_exposure.loc[sl], net_exposure=net_exposure.loc[sl],
        contributions=contributions, book=book, metrics=m, diagnostics=diagnostics,
    )


def format_report(result: AlphaResult, meta: dict | None = None) -> str:
    """A terminal scorecard, in the same spirit as backtest/metrics.print_report."""
    m, d = result.metrics, result.diagnostics
    meta = meta or {}
    lines = []
    lines.append("=" * 60)
    lines.append("  MARGRABE CROSS-SECTIONAL ALPHA  -  long/short, daily rebalance")
    lines.append("=" * 60)
    if meta:
        lines.append(f"  Universe        : {meta.get('n_stocks', '?')} stocks  "
                     f"({meta.get('start', '?')} -> {meta.get('end', '?')})")
        if meta.get("dropped"):
            lines.append(f"  Dropped (data)  : {', '.join(meta['dropped'])}")
    lines.append(f"  Neutralization  : {d['neutralization']}   "
                 f"Costs: {d['product']} (~{d['buy_cost_bps']}/{d['sell_cost_bps']} bps buy/sell)")
    lines.append(f"  Warmup ends     : {d['live_start']}  ({d['warmup_days']} trading days)")
    lines.append("  " + "-" * 56)
    lines.append(f"  Period          : {m.get('years', 0)} yrs ({m.get('live_days', 0)} live days)")
    lines.append(f"  Active days      : {m['active_days_pct']}%   "
                 f"(days the book actually holds a position)")
    lines.append(f"  Avg gross/net    : {m['avg_gross_exposure']} / {m['avg_net_exposure']}")
    lines.append(f"  Ann. turnover    : {m['ann_turnover_x']}x  "
                 f"(avg {m['avg_daily_turnover']*100:.2f}%/day)")
    lines.append("  " + "-" * 56)
    lines.append(f"  Total return     : {m.get('return_pct', 0):+.2f}%   "
                 f"(Rs {m.get('net_pnl', 0):,.0f})")
    lines.append(f"  CAGR             : {m.get('cagr_pct', 0):+.2f}%")
    lines.append(f"  Ann. volatility  : {m['ann_vol_pct']}%")
    lines.append(f"  Sharpe / Sortino : {m.get('sharpe', 0)} / {m['sortino']}")
    lines.append(f"  Max drawdown     : {m.get('max_drawdown_pct', 0)}%   Calmar: {m['calmar']}")
    lines.append(f"  Hit rate         : {m['hit_rate_pct']}%   "
                 f"(best {m['best_day_pct']}% / worst {m['worst_day_pct']}%)")
    lines.append("=" * 60)
    if not d["ever_active"]:
        lines.append("  NOTE: the book never took a position in this window - the jump")
        lines.append("  filter `jp` needs a single-day move of >= +12.2%, which none of")
        lines.append("  these large caps made. Extend the history or raise `jump_power`")
        lines.append("  to see the alpha trade. (This is the literal expression's output.)")
    return "\n".join(lines)
