"""
Scores a backtest. Turns a list of completed trades + an equity curve into the
numbers that tell you whether a strategy is worth anything — all net of costs.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class Trade:
    symbol: str
    entry_date: object
    exit_date: object
    entry_price: float
    exit_price: float
    quantity: int
    pnl: float          # net profit/loss in Rs, after all charges


def summarize(trades: list[Trade], equity_curve: list[float], starting_capital: float) -> dict:
    """Compute headline metrics. `equity_curve` is account value per bar."""
    if not trades:
        return {"trades": 0, "note": "No trades were generated."}

    pnls = [t.pnl for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]

    net_pnl = sum(pnls)
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))

    # Max drawdown: worst peak-to-trough drop in account value.
    peak = -math.inf
    max_dd = 0.0
    for value in equity_curve:
        peak = max(peak, value)
        if peak > 0:
            max_dd = max(max_dd, (peak - value) / peak)

    # Sharpe from per-bar returns (annualized for daily bars: ~252 trading days).
    PERIODS_PER_YEAR = 252
    rets = []
    for i in range(1, len(equity_curve)):
        prev = equity_curve[i - 1]
        if prev > 0:
            rets.append((equity_curve[i] - prev) / prev)
    if len(rets) > 1:
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
        std = math.sqrt(var)
        sharpe = (mean / std * math.sqrt(PERIODS_PER_YEAR)) if std > 0 else 0.0
    else:
        sharpe = 0.0

    # Length of the test period in years, from the number of daily bars.
    years = len(equity_curve) / PERIODS_PER_YEAR if equity_curve else 0.0

    # Turnover: total value traded = sum of every buy leg + every sell leg.
    turnover = sum(t.entry_price * t.quantity + t.exit_price * t.quantity for t in trades)

    # Annualised figures.
    ending = starting_capital + net_pnl
    if years > 0 and starting_capital > 0 and ending > 0:
        cagr = (ending / starting_capital) ** (1 / years) - 1   # compound annual growth
    else:
        cagr = 0.0
    ann_pnl = (net_pnl / years) if years > 0 else 0.0           # simple annual average
    ann_turnover = (turnover / years) if years > 0 else 0.0

    return {
        "trades": len(trades),
        "years": round(years, 2),
        "net_pnl": round(net_pnl, 2),
        "return_pct": round(net_pnl / starting_capital * 100, 2),       # total, whole period
        "cagr_pct": round(cagr * 100, 2),                                # annualised return
        "annualised_pnl": round(ann_pnl, 2),                             # avg P&L per year
        "turnover": round(turnover, 2),                                  # total value traded
        "annualised_turnover": round(ann_turnover, 2),                   # value traded per year
        "win_rate_pct": round(len(wins) / len(trades) * 100, 1),
        "profit_factor": round(gross_profit / gross_loss, 2) if gross_loss > 0 else float("inf"),
        "expectancy": round(net_pnl / len(trades), 2),
        "avg_win": round(sum(wins) / len(wins), 2) if wins else 0.0,
        "avg_loss": round(sum(losses) / len(losses), 2) if losses else 0.0,
        "max_drawdown_pct": round(max_dd * 100, 1),
        "sharpe": round(sharpe, 2),
    }


def summarize_equity(equity_curve: list[float], starting_capital: float, turnover: float = 0.0) -> dict:
    """
    Metrics derived purely from an equity curve (for strategies like rebalancing
    alphas that don't produce discrete entry/exit trade pairs).
    """
    if not equity_curve:
        return {"note": "Empty equity curve."}

    PERIODS_PER_YEAR = 252
    ending = equity_curve[-1]
    net_pnl = ending - starting_capital

    peak = -math.inf
    max_dd = 0.0
    for value in equity_curve:
        peak = max(peak, value)
        if peak > 0:
            max_dd = max(max_dd, (peak - value) / peak)

    rets = []
    for i in range(1, len(equity_curve)):
        prev = equity_curve[i - 1]
        if prev > 0:
            rets.append((equity_curve[i] - prev) / prev)
    if len(rets) > 1:
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
        std = math.sqrt(var)
        sharpe = (mean / std * math.sqrt(PERIODS_PER_YEAR)) if std > 0 else 0.0
    else:
        sharpe = 0.0

    years = len(equity_curve) / PERIODS_PER_YEAR
    ann_factor = (1 / years) if years > 0 else 0.0
    cagr = (ending / starting_capital) ** ann_factor - 1 if (years > 0 and starting_capital > 0 and ending > 0) else 0.0

    return {
        "years": round(years, 2),
        "net_pnl": round(net_pnl, 2),
        "return_pct": round(net_pnl / starting_capital * 100, 2),
        "cagr_pct": round(cagr * 100, 2),
        "annualised_pnl": round(net_pnl / years, 2) if years > 0 else 0.0,
        "turnover": round(turnover, 2),
        "annualised_turnover": round(turnover / years, 2) if years > 0 else 0.0,
        "max_drawdown_pct": round(max_dd * 100, 1),
        "sharpe": round(sharpe, 2),
    }


def print_report(symbol: str, m: dict) -> None:
    print(f"\n  -- {symbol} " + "-" * (40 - len(symbol)))
    if m.get("trades", 0) == 0:
        print(f"     {m.get('note', 'No trades.')}")
        return
    print(f"     Period:           {m['years']} yrs, {m['trades']} trades")
    print(f"     Win rate:         {m['win_rate_pct']}%   profit factor {m['profit_factor']}")
    print(f"     Max drawdown:     {m['max_drawdown_pct']}%")
    print(f"     -- whole period --")
    print(f"     Net P&L:          Rs {m['net_pnl']:>14,.2f}  ({m['return_pct']:+.2f}%)")
    print(f"     Turnover:         Rs {m['turnover']:>14,.2f}")
    print(f"     -- annualised --")
    print(f"     CAGR:             {m['cagr_pct']:+.2f}%")
    print(f"     P&L / year:       Rs {m['annualised_pnl']:>14,.2f}")
    print(f"     Turnover / year:  Rs {m['annualised_turnover']:>14,.2f}")
    print(f"     Sharpe (annual):  {m['sharpe']}")
