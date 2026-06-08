"""
The "Margrabe" cross-sectional alpha — implemented verbatim from the expression.

This is a WorldQuant-BRAIN-style alpha: every day it produces a number for *every*
stock at once (a cross-section), built from cross-sectional `rank`/`scale`/
`group_backfill` and time-series `ts_*` operators. It is NOT a per-stock buy/sell
strategy, so it runs through backtest/alpha_backtest.py (the cross-sectional engine),
not the single-name engine in backtest/engine.py.

The original expression (operators live in strategies/alpha_ops.py):

    e = 2.71828; q = dividend;
    S1 = high - low;            S2 = ts_delay(S1, 2);   T = 250;
    sigma = ts_std_dev(S1, T);
    d1 = log(S1/S2) + (q + sigma^2/2)*T/sigma*sqrt(T);
    d2 = d1 - sigma*sqrt(T);
    Margrabe = e^(-q*T)*S1*rank(d1) - e^(-q*T)*S2*rank(d2);
    a = -group_backfill(scale(Margrabe), market, 20);
    cp = (1 + returns)^6 - 1;   jp = if_else(cp >= 1, 1, 0);
    ts_decay_linear(trade_when(volume > ts_mean(volume, 22), a*jp, -1), 120)

Faithful-reading notes (kept literal on purpose):
  • `d1`'s tail is `(q + σ²/2)*T/σ*sqrt(T)` evaluated LEFT-TO-RIGHT
    (= (q+σ²/2)·T·√T / σ), NOT the textbook Black-Scholes `…/(σ√T)`.
  • `returns` is the 1-day close-to-close return, so the jump filter `jp` only
    fires when (1+r)^6 ≥ 2, i.e. a single-day move of ≥ 2^(1/6)-1 ≈ +12.2%.
    On large caps that is rare, so the book is FLAT most days — that is the honest
    output of this expression, not a bug. `jump_power` is exposed so you can explore
    a less restrictive threshold (higher power = triggers on smaller moves), but the
    default 6 is the literal alpha.
  • `dividend` is the raw per-share amount (0 on most days). On an ex-dividend day
    e^(-q*T) collapses toward 0 for that name — again, literal to the formula.
"""
from __future__ import annotations

import pandas as pd

from strategies import alpha_ops as op


def margrabe_alpha(
    panel: dict[str, pd.DataFrame],
    groups: dict[str, str],
    *,
    sigma_window: int = 250,   # T
    jump_power: int = 6,       # the `6` in (1 + returns)^6
    decay: int = 120,          # ts_decay_linear window
    volume_window: int = 22,   # ts_mean(volume, 22)
    backfill_days: int = 20,   # group_backfill lookback
) -> pd.DataFrame:
    """Return the alpha panel (dates × stocks): the raw signal/target weights."""
    high = panel["high"]
    low = panel["low"]
    volume = panel["volume"]
    returns = panel["returns"]
    dividend = panel["dividend"]

    e = op.E
    q = dividend
    S1 = high - low
    S2 = op.ts_delay(S1, 2)
    T = sigma_window
    sigma = op.ts_std_dev(S1, T)

    d1 = op.log(S1 / S2) + (q + sigma ** 2 / 2) * T / sigma * op.sqrt(T)
    d2 = d1 - sigma * op.sqrt(T)
    margrabe = op.power(e, -q * T) * S1 * op.rank(d1) - op.power(e, -q * T) * S2 * op.rank(d2)
    a = -op.group_backfill(op.scale(margrabe), groups, backfill_days)

    cp = op.power(1 + returns, jump_power) - 1
    jp = op.if_else(cp >= 1, 1, 0)

    trigger = volume > op.ts_mean(volume, volume_window)
    alpha = op.ts_decay_linear(op.trade_when(trigger, a * jp, -1), decay)
    return alpha
