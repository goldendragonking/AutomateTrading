# Research Workflow

A practical, step-by-step guide to using this platform to find out whether a
trading idea actually has an edge — and to kill the ones that don't *before* they
cost you money.

> New here? Read [`README.md`](README.md) first for what the platform is and how
> it's wired. This doc is the **day-to-day playbook** for doing research with it.

---

## The loop

```
   ┌─────────────────────────────────────────────────────────┐
   │                                                          │
   ▼                                                          │
 (1) Idea ─▶ (2) Write strategy ─▶ (3) Backtest ─▶ (4) Walk-forward
                                          │              │
                                  looks bad? ◀───────────┤ fails? (overfit/loss)
                                  tweak & repeat         │
                                                         ▼ passes
                                              (5) Paper-trade (simulate)
                                                         │
                                                         ▼ holds up
                                              (6) Paper-trade (live, real-time)
                                                         │
                                                         ▼ still holds up
                                              (7) Decide — real money is a
                                                  separate, deliberate step
```

**The golden rule:** never let a strategy advance a stage until it earns it. Most
ideas die at stage 4 (walk-forward). That's the platform working, not failing.

---

## Stage 1 — Form a hypothesis

Write down, in one sentence, *why* the strategy should make money. Examples:

- "Stocks that break above their 20-day high keep rising for a few days." (momentum)
- "After a sharp 3-day drop, large-caps bounce." (mean reversion)
- "When the 20-day average crosses above the 50-day, an uptrend has begun." (trend)

If you can't state the *why*, you're curve-fitting, not researching. A vague idea
("buy when RSI is low-ish and volume is kinda high") will look great on past data
and fail live — that's exactly what stage 4 is built to catch.

---

## Stage 2 — Write the strategy

Every strategy is a small class with one method that returns a `Signal`. Start by
copying the example:

```
strategies/examples/ma_crossover.py   ← copy this
```

The contract (see `strategies/base.py`):

```python
from strategies.base import Strategy, Signal, Action, Bar, HOLD

class MyStrategy(Strategy):
    name = "my_strategy"

    def __init__(self, lookback: int = 20):
        self.lookback = lookback
        self.reset()

    def reset(self):
        # Clear all state here. Called once before each symbol's run.
        self._closes = []

    def on_bar(self, bar: Bar) -> Signal:
        # Called for every bar (daily in backtest). Return a Signal.
        self._closes.append(bar.close)
        if len(self._closes) < self.lookback:
            return HOLD
        # ... your logic ...
        if some_buy_condition:
            return Signal(Action.BUY, reason="why I'm buying")
        if some_sell_condition:
            return Signal(Action.SELL, reason="why I'm selling")
        return HOLD
```

Rules of the engine you're writing for:
- **Long-only, one position per symbol.** A `BUY` opens; a `SELL` closes. Repeated
  `BUY`s while already in are ignored. (No shorting yet.)
- **`reset()` must clear everything.** Walk-forward runs your strategy many times on
  different slices — leftover state between runs will corrupt results.
- **Always give a `reason`.** It shows up in the trade log and dashboard, and makes
  debugging a strategy's behaviour far easier.

### Plugging your strategy into the tools

Right now the entry points import `MACrossover` directly. To test *your* class, do
the simplest thing: **put your logic inside `on_bar()` of a copied file and swap the
import** in these three places:

| File | Line to change |
|---|---|
| `backtest/engine.py` | `from strategies.examples.ma_crossover import MACrossover` |
| `analysis/walkforward.py` | same import (also update `PARAM_GRID` to your params) |
| `main.py` | same import |

(Or just edit the body of `ma_crossover.py` itself and keep the name — every tool
picks it up automatically.)

---

## Stage 3 — Backtest (the quick look)

```powershell
python -m backtest.engine --symbols SBIN,TCS,RELIANCE --years 5
#   or interactively pick stocks:
python -m backtest.engine
```

What you get per stock: net P&L, win rate, profit factor, max drawdown, Sharpe.

**How to read it:**
- This is the **optimistic** view — the strategy is being run on data you may have
  designed it around. A good backtest is *necessary but not sufficient*.
- If it loses money even here, stop — fix the idea or drop it.
- If it looks good, **do not get excited yet.** Go to stage 4.

> The example MA-crossover shows +54% on SBIN here. It is still a *bad* strategy
> (see stage 4). This is the single most important lesson in the whole platform.

---

## Stage 4 — Walk-forward (the gate that matters)

```powershell
python -m analysis.walkforward --symbols SBIN,TCS,RELIANCE --years 5 --folds 4
```

This optimizes parameters on past data, then tests them on data the strategy has
**never seen** — repeatedly, rolling forward. The out-of-sample (OOS) result is the
honest one.

**Read the verdict:**

| Verdict | Meaning | Action |
|---|---|---|
| 🟢 **PROMISING** | Positive OOS P&L, efficiency ≥ 0.5 | Advance to stage 5 |
| 🟡 **SUSPECT** | Positive OOS but it faded a lot vs in-sample | Risky — investigate, probably overfit |
| 🔴 **REJECT** | Loses money out-of-sample | Kill it. Do not paper-trade it. |

**Walk-forward efficiency** = OOS return ÷ in-sample return.
- Near or above **1.0** → the edge generalizes. 
- Near **0** or **negative** → the backtest was luck/overfit.

Watch the per-fold table: if in-sample is consistently green but OOS is a coin
flip, that's the textbook overfitting signature — discard the strategy.

> The example MA-crossover gets **REJECTED** on SBIN, TCS and RELIANCE — its
> backtest profits were a mirage. This is correct behaviour.

---

## Stage 5 — Paper-trade through the engine (offline)

A strategy that survives walk-forward gets run through the *actual live trading
engine*, replaying history — same code path as real-time, but offline and free:

```powershell
python main.py --simulate --symbols SBIN,TCS --years 2 --capital 500000 --per-trade 100000
```

Why this stage exists even after walk-forward: it exercises the **full machinery**
your live trades will use — position sizing, the daily-loss circuit breaker,
intraday square-off, slippage, order-rejection logic, portfolio accounting across
multiple symbols at once. Bugs that don't show up in a single-symbol backtest
surface here.

Results are saved to `storage/paper.db` and shown in the dashboard's **Live tab**.

---

## Stage 6 — Paper-trade live (real-time)

Forward-test on real ticks, still simulated:

```powershell
python main.py --live --symbols SBIN,TCS --intraday
```

This is the truest test short of real money: the strategy faces data that did not
exist when you built it, in real market conditions, with no hindsight possible.
Let it run for days/weeks and compare its live behaviour to the backtest.

> ⚠️ Live mode needs your `config/.env` credentials and has two unverified spots
> (scrip-code mapping, tick parsing) — see the README's Getting Started warning.

---

## Stage 7 — Decide

Only consider real money if a strategy cleared **every** stage: profitable
backtest, **positive out-of-sample walk-forward**, clean simulate run, and
consistent live paper-trading over a meaningful period. Even then, going live is a
deliberate, separate, regulated step this codebase intentionally does not automate.

---

## How to read the metrics (plain English)

| Metric | What it means | Rough bar |
|---|---|---|
| **Net P&L** | Money made after all costs | > 0 |
| **Profit factor** | Total wins ÷ total losses | > 1.3 |
| **Win rate** | % of trades that made money | context-dependent* |
| **Expectancy** | Average profit per trade | > 0 |
| **Max drawdown** | Worst peak-to-trough drop | low enough to stomach |
| **Sharpe** | Return per unit of bumpiness | > 1.0 is good |
| **Walk-forward efficiency** | OOS ÷ IS performance | closer to 1 = generalizes |

\* A low win rate can still be very profitable if wins are much bigger than losses
(trend-following), and a high win rate can lose money if the occasional loss is
huge. Always read win rate *together* with average win vs average loss.

---

## Common ways to fool yourself (and how this platform stops you)

| Trap | What it looks like | The guard |
|---|---|---|
| **Overfitting** | Amazing backtest, terrible live | Walk-forward (stage 4) |
| **Ignoring costs** | Profitable "gross", loss after fees | Costs baked into every fill |
| **Look-ahead bias** | Using info you wouldn't have had in real time | `on_bar` only sees past bars |
| **Survivorship** | Testing only today's winners | Test varied symbols, not just stars |
| **Too few trades** | "90% win rate!" over 4 trades | Trust results with many trades |
| **Cherry-picking** | One great stock, ignore the rest | Test the whole watchlist |

---

## A sensible first session

```powershell
# 1. See the (flawed) example's optimistic backtest
python -m backtest.engine --symbols SBIN,TCS,RELIANCE --years 5

# 2. Watch walk-forward reject it — understand WHY
python -m analysis.walkforward --symbols SBIN,TCS,RELIANCE --years 5 --folds 4

# 3. Run the engine end-to-end and view it in the dashboard
python main.py --simulate --symbols SBIN,TCS --years 2
python -m streamlit run dashboard/app.py     # open the Live tab

# 4. Now copy ma_crossover.py, write YOUR idea, and repeat steps 1-3
```

The goal isn't to make the example work — it's to internalize the discipline:
**an edge only counts if it survives data it has never seen.**
