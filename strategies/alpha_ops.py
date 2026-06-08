"""
Alpha operators (WorldQuant-style), implemented on a price *panel*.

A "panel" is a DataFrame with dates as the index and one column per stock. These
operators let you write cross-sectional alpha expressions almost verbatim, e.g.

    -rank(ts_zscore(close / ts_mean(close, 20), 5))

becomes

    -cs_rank(ts_zscore(closes / ts_mean(closes, 20), 5))

  • ts_*  operators work DOWN each column (through time, per stock).
  • cs_*  operators work ACROSS each row (across stocks, one day).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ts_mean(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """Rolling mean over the last d days (per stock)."""
    return x.rolling(d, min_periods=d).mean()


def ts_std(x: pd.DataFrame, d: int) -> pd.DataFrame:
    return x.rolling(d, min_periods=d).std()


def ts_zscore(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """
    Z-score over a trailing window: how far today's value is from its own recent
    average, in standard deviations. (x - mean_d) / std_d.
    """
    return (x - ts_mean(x, d)) / ts_std(x, d)


def cs_rank(x: pd.DataFrame, rate: int = 2) -> pd.DataFrame:
    """
    Cross-sectional rank: for each day, rank stocks against each other and map to
    evenly-spaced numbers in [0, 1]. Reduces the impact of outliers. (`rate` is
    accepted for signature compatibility; standard percentile rank is used.)
    """
    return x.rank(axis=1, pct=True)


# ── Time-series operators (work down each column / per stock) ────────────────────

def ts_delay(x, d: int):
    """Value of x, d days ago."""
    return x.shift(d)


def ts_delta(x, d: int):
    """Change over d days: x today minus x d days ago."""
    return x - x.shift(d)


def ts_sum(x, d: int):
    """Rolling sum over the last d days."""
    return x.rolling(d, min_periods=d).sum()


def ts_min(x, d: int):
    return x.rolling(d, min_periods=d).min()


def ts_max(x, d: int):
    return x.rolling(d, min_periods=d).max()


def ts_decay_linear(x, d: int):
    """
    Linearly-weighted moving average over the last d days, where the MOST RECENT
    value gets the largest weight. Weights are 1 (oldest) .. d (newest).

    Example: ts_decay_linear([2,4,6,8,10], 3) -> last value uses [6,8,10] with
    weights [1,2,3]: (6*1 + 8*2 + 10*3) / (1+2+3) = 52/6 ≈ 8.67.
    """
    weights = np.arange(1, d + 1, dtype=float)
    wsum = weights.sum()
    return x.rolling(d, min_periods=d).apply(lambda v: np.dot(v, weights) / wsum, raw=True)


def ts_rank(x, d: int):
    """Where today's value ranks within its own last d days, scaled to [0, 1]."""
    return x.rolling(d, min_periods=d).apply(
        lambda v: pd.Series(v).rank(pct=True).iloc[-1], raw=False)


def ts_corr(x: pd.DataFrame, y: pd.DataFrame, d: int) -> pd.DataFrame:
    """Rolling correlation between two panels over d days (per stock)."""
    return x.rolling(d, min_periods=d).corr(y)


# ── Cross-sectional / element-wise operators ─────────────────────────────────────

def scale(x: pd.DataFrame, a: float = 1.0) -> pd.DataFrame:
    """Rescale each day so the absolute values sum to `a` (gross exposure = a)."""
    denom = x.abs().sum(axis=1).replace(0, np.nan)
    return x.div(denom, axis=0) * a


def signed_power(x, e: float):
    """Raise to a power while keeping the sign: sign(x) * |x|^e."""
    return np.sign(x) * (np.abs(x) ** e)


def neutralize(x: pd.DataFrame, groups: dict | None = None) -> pd.DataFrame:
    """
    Demean the signal so it becomes long/short balanced (positive = long, negative
    = short, summing to ~0). With `groups` (a {symbol: sector} map) it demeans
    WITHIN each sector each day, removing any net sector bet — i.e. sector-neutral.
    Without groups it demeans across the whole universe (market-neutral).
    """
    if not groups:
        return x.sub(x.mean(axis=1), axis=0)

    from collections import defaultdict
    buckets = defaultdict(list)
    for col in x.columns:
        buckets[groups.get(col, "Other")].append(col)

    out = x.copy()
    for cols in buckets.values():
        sub = x[cols]
        out[cols] = sub.sub(sub.mean(axis=1), axis=0)
    return out


def alpha_zscore_reversion(closes: pd.DataFrame, mean_window: int = 20, z_window: int = 5,
                           decay: int = 0) -> pd.DataFrame:
    """
    The target alpha:  -rank( ts_zscore( close / ts_mean(close, 20), 5 ) )

    With `decay` > 1, the WHOLE signal is smoothed by a linear decay as the
    OUTERMOST operation — i.e. ts_decay_linear( -rank( ts_zscore(...) ), decay ).
    Smoothing reduces day-to-day flips (and thus turnover).

    Returns a raw alpha panel. Sector-/market-neutralization (which turns it into a
    signed long/short book) is applied separately via neutralize().
    """
    ratio = closes / ts_mean(closes, mean_window)
    sig = -cs_rank(ts_zscore(ratio, z_window))
    if decay and decay > 1:
        sig = ts_decay_linear(sig, decay)   # decay is the outermost function
    return sig


# ── WorldQuant operators used by the Margrabe alpha ──────────────────────────────
#
# These complete the operator set so the Margrabe expression (strategies/margrabe.py)
# reads almost verbatim. Same panel convention: ts_* go DOWN columns (through time),
# rank goes ACROSS rows (across stocks), and the element-wise helpers (log/sqrt/
# power/if_else) just wrap numpy so the maths looks like the original formula.

E = float(np.e)   # the constant `e` (2.71828...) in the alpha expression


def ts_std_dev(x: pd.DataFrame, d: int) -> pd.DataFrame:
    """WorldQuant name for ts_std — trailing standard deviation over d days."""
    return ts_std(x, d)


def rank(x: pd.DataFrame, rate: int = 2) -> pd.DataFrame:
    """WorldQuant name for cs_rank — cross-sectional percentile rank (0..1)."""
    return cs_rank(x, rate)


def log(x):
    """Natural log, element-wise. NaN where x <= 0 (e.g. a zero high-low range)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(x)


def sqrt(x):
    """Square root, element-wise — works on a scalar (sqrt(T)) or a panel."""
    with np.errstate(invalid="ignore"):
        return np.sqrt(x)


def power(base, exp):
    """`base ** exp`, element-wise. Either side may be a scalar or a panel."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.power(base, exp)


def if_else(condition, a, b):
    """
    Vectorised ternary: `a` where `condition` is True, else `b`. `condition` is a
    boolean panel; `a`/`b` may be panels or scalars. Returns a panel shaped like the
    condition. (A NaN in the condition compares False, so it takes `b`.)
    """
    out = np.where(np.asarray(condition), a, b)
    if isinstance(condition, pd.DataFrame):
        return pd.DataFrame(out, index=condition.index, columns=condition.columns)
    return out


def trade_when(trigger, alpha: pd.DataFrame, exit_trigger) -> pd.DataFrame:
    """
    Stateful position logic (WorldQuant `trade_when`), applied per stock through time:

      • where `exit_trigger` > 0  → go flat (NaN) and stay flat,
      • else where `trigger` > 0   → adopt the new `alpha` value,
      • else                       → HOLD yesterday's value.

    `trigger` is typically a boolean panel (volume > average); `exit_trigger` may be a
    panel or a scalar (-1 means "never force an exit"). NaN means "no position", so a
    held NaN simply means the book hasn't taken this name on yet.
    """
    alpha = alpha if isinstance(alpha, pd.DataFrame) else pd.DataFrame(alpha)
    trig = np.asarray(trigger > 0)
    vals = alpha.to_numpy(dtype=float)
    if np.isscalar(exit_trigger):
        ex = np.full(vals.shape, bool(exit_trigger > 0))
    else:
        ex = np.asarray(exit_trigger > 0)

    out = np.full(vals.shape, np.nan)
    prev = np.full(vals.shape[1], np.nan)
    for t in range(vals.shape[0]):
        cur = prev.copy()
        row = trig[t]
        cur[row] = vals[t][row]      # update the names we trade today
        cur[ex[t]] = np.nan          # close the names whose exit fired
        out[t] = cur
        prev = cur
    return pd.DataFrame(out, index=alpha.index, columns=alpha.columns)


def group_backfill(x: pd.DataFrame, groups, d: int, std: float = 4.0) -> pd.DataFrame:
    """
    Fill missing alpha values from the stock's GROUP — a faithful approximation of
    WorldQuant `group_backfill`.

    Each day a group's value is the cross-sectional mean of its non-missing members
    (here the `market` sector). A NaN entry is filled with that group mean; if the
    whole group is NaN that day, the most recent group mean within the last `d` days
    is carried forward. Present values pass through unchanged. (`std` outlier-trim is
    accepted for signature parity with the platform operator; a plain mean is used.)
    """
    from collections import defaultdict

    if not isinstance(groups, dict):
        groups = {col: groups for col in x.columns}   # one shared group

    buckets: dict[str, list] = defaultdict(list)
    for col in x.columns:
        buckets[groups.get(col, "Other")].append(col)

    out = x.copy()
    for cols in buckets.values():
        block = x[cols]
        gmean = block.mean(axis=1).ffill(limit=d)        # group value, carried up to d days
        out[cols] = block.where(block.notna(), gmean, axis=0)
    return out
