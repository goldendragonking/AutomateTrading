# Algo Trading Research Platform (Sharekhan)

A **retail strategy-research and paper-trading platform** in Python.

Its job is to answer one honest question: **"Does this trading strategy actually make money after costs?"** — *without risking a single rupee.* It backtests strategies on years of historical data, forward-tests the survivors on live market data, and simulates every trade. It does **not** place real orders.

> ⚠️ **This system never trades real money.** It only reads market data and *simulates* buying/selling. Real order placement is deliberately kept out of the codebase. See [Safety guarantees](#safety-guarantees).

> 📓 **Want the day-to-day playbook for researching strategies?** See [`RESEARCH.md`](RESEARCH.md) — how to go from an idea to a tested, de-risked strategy.

---

## Why this exists

Most retail "algo" strategies look profitable on paper and lose money in reality, because of three things:

1. **Costs** — brokerage, taxes (STT/GST), and slippage quietly eat the edge.
2. **Overfitting** — a strategy tuned to past data fails on new data.
3. **Wishful testing** — people watch a strategy live for a week and call it a winner.

This platform is built to defeat all three: it measures profit **net of realistic costs**, validates on **out-of-sample** data, and forces strategies to survive **both** a long historical backtest **and** live forward paper-testing before you'd ever consider real money.

---

## How it works (the big picture)

```
  HISTORICAL DATA                    LIVE DATA
  (5 years, daily)                   (real-time, intraday)
        │                                  │
        ▼                                  ▼
  ┌───────────┐                      ┌───────────┐
  │ BACKTEST  │   same strategy      │   LIVE    │
  │  ENGINE   │◄────  code  ────────►│  PAPER    │
  │           │                      │  TRADING  │
  └─────┬─────┘                      └─────┬─────┘
        │                                  │
        ▼                                  ▼
   net P&L, Sharpe,                  simulated fills,
   drawdown, etc.                    virtual portfolio
        │                                  │
        └──────────────┬───────────────────┘
                       ▼
                  DASHBOARD
            (see results & monitor live)
```

A strategy you write is run **unchanged** in two places: against 5 years of history (fast, to find an edge) and against the live market (slow, to confirm it holds up). Both report results to one dashboard.

### The validation pipeline

1. **Backtest** the strategy on **5 years of daily data** → throw it away if it loses after costs.
2. **Walk-forward test** the survivors (train on older data, test on newer) → throw away the overfit ones.
3. **Live paper-trade** the rest on real-time Sharekhan data → confirm it works forward, with no real money.
4. **Monitor** everything in the dashboard.
5. *(Only if a strategy clears all of the above)* — a deliberate, manual decision to ever go live.

---

## The data strategy ("Option C — Hybrid")

Sharekhan's API has a hard limit that shapes this whole project:

| Data type | How far back Sharekhan gives | Used for |
|---|---|---|
| **Daily / EOD** | Since inception (5+ years) ✅ | The 5-year backtest |
| **Intraday (minute)** | **Only the last 7 days** ❌ | Not enough for backtesting |

There is **no free source of 5-year intraday minute data** for Indian markets. So we split the problem:

- **Backtesting** uses **free 5-year daily data** (from `jugaad-data` / `getbhavcopy`) — deep history, zero cost.
- **Intraday testing** is done **live and forward** via the Sharekhan WebSocket feed (paper-traded), and the platform **saves every live tick into its own archive** — so over time you build a proprietary minute-level dataset for free.

This gives real 5-year depth *now* (daily) and growing intraday history *over time*, with no upfront data cost. You can later plug in a paid intraday vendor if a strategy proves worth it.

---

## Project structure — what each part does

```
Sharekhan/
├── config/
│   ├── .env.example          # Template for your secrets; copy to .env and fill in
│   └── watchlist.txt         # Your editable stock list (the picker menu)
│
├── data/                     # Everything about GETTING market data
│   ├── client.py             # Sharekhan login flow (browser redirect → access token)
│   ├── feed.py               # Tick stream: SimulatedFeed (offline) + SharekhanLiveFeed
│   ├── bars.py               # Turns ticks into candles AND archives them (your own
│   │                         #   intraday history that Sharekhan's 7-day limit can't give)
│   └── historical/
│       ├── eod_fetcher.py    # Downloads 5 years of free daily data (jugaad-data)
│       └── store.py          # Local Parquet archive (fast re-use, dedup)
│
├── strategies/               # Your trading IDEAS live here
│   ├── base.py               # The template every strategy follows:
│   │                         #   on_bar(bar) and on_tick(tick) → BUY / SELL / HOLD
│   └── examples/
│       └── ma_crossover.py   # Worked example (a placeholder — fails the overfit test!)
│
├── backtest/                 # Tests a strategy against HISTORY
│   ├── engine.py             # Stock picker + replays daily bars through the strategy
│   ├── costs.py              # Realistic Indian charges: brokerage, STT, GST, slippage
│   └── metrics.py            # Scores results: net P&L, Sharpe, drawdown, win rate…
│
├── analysis/
│   └── walkforward.py        # Overfitting check: optimize on past data, test on unseen
│
├── engine/                   # LIVE PAPER TRADING (simulated, no real orders)
│   ├── paper_broker.py       # Simulates fills at live prices (+ slippage/fees)
│   ├── portfolio.py          # Tracks virtual cash, holdings, profit & loss
│   ├── risk.py               # Position limits, daily loss cap, intraday square-off
│   └── runner.py             # Wires feed → bars → strategy → broker → portfolio → storage
│
├── storage/
│   ├── db.py                 # SQLite (paper.db): stores bars, fills, equity curve
│   └── historical/           # Cached daily data (auto-created)
│
├── dashboard/
│   └── app.py                # Web dashboard (Streamlit): backtest + walk-forward + live
│
├── main.py                   # Live paper-trading entry point (--simulate / --live)
├── requirements.txt
└── README.md                 # This file
```

### One-line summary of each folder

| Folder | What it does |
|---|---|
| `config/` | Stores your private API keys |
| `data/` | Fetches market data (both live and historical) |
| `strategies/` | Where you write your trading logic |
| `backtest/` | Tests a strategy on past data and scores it |
| `analysis/` | Checks whether results are real or just overfitting |
| `engine/` | Simulates live trading with fake money |
| `storage/` | Saves all data and results to a database |
| `dashboard/` | A web page to see everything |

---

## How profit is judged

A strategy is only interesting if it clears these bars **after** all costs:

| Metric | Plain meaning | Rough "worth it" level |
|---|---|---|
| **Net P&L** | Money made after all fees | Positive |
| **Profit factor** | Total wins ÷ total losses | > 1.3 |
| **Sharpe ratio** | Return vs. how bumpy the ride was | > 1.0 |
| **Max drawdown** | Worst drop from a peak | Low enough to stomach |
| **Expectancy** | Average profit per trade | Positive |
| **Out-of-sample** | Performance on unseen data | Shouldn't collapse vs. in-sample |

If the backtest looks great but out-of-sample collapses, the strategy is overfit — discard it. That honesty is the entire point.

---

## Safety guarantees

This platform **cannot accidentally place a real trade**, by design:

- The Sharekhan order functions (`placeOrder`, `modifyOrder`, `cancelOrder`) are **never imported** into the running code path.
- All "trades" go through `engine/paper_broker.py`, which only updates a virtual portfolio.
- Going live would require a deliberate, separate, manually-added module — it does not exist in this codebase.

You can run this all day connected to your real account and it will only ever *watch* and *simulate*.

> **Regulatory note (India):** SEBI rules govern automated *order placement* for retail traders. Because this platform only does research and simulation, those rules don't apply here. They would only matter if/when you deliberately build a live-order path — a separate, regulated step.

---

## Getting started

**1. Install** (Python 3.10+):
```powershell
pip install -r requirements.txt
```

**2. Backtest first — no account needed.** The backtest and walk-forward run on free public daily data, so you can research strategies immediately without any Sharekhan credentials.

**3. For live paper-trading**, copy `config/.env.example` → `config/.env` and fill in your Sharekhan **API key, secret, and vendor key** (from the Sharekhan developer portal). Still simulated — no real orders.

### Commands (all tested and working)

```powershell
# Backtest — interactive stock picker, then runs and scores
python -m backtest.engine
#   or name them directly:
python -m backtest.engine --symbols TCS,SBIN,RELIANCE --years 5

# Portfolio backtest — one SHARED capital pool with a per-stock weight cap
python -m backtest.engine --portfolio --symbols TCS,SBIN,RELIANCE --capital 1000000 --max-weight 10

# Walk-forward — the overfitting check (the number that matters)
python -m analysis.walkforward --symbols SBIN,TCS --years 5 --folds 4

# Paper-trade OFFLINE — replays history through the full live engine (no creds)
python main.py --simulate --symbols SBIN,TCS --years 2

# Paper-trade LIVE — real-time Sharekhan ticks, still simulated fills (needs .env)
python main.py --live --symbols SBIN,TCS --intraday

# Dashboard — point-and-click backtest + walk-forward, with charts
python -m streamlit run dashboard/app.py
#   (use `python -m streamlit`, not bare `streamlit`, if the command isn't on PATH)
```

**Write your own strategy:** copy `strategies/examples/ma_crossover.py`, change the logic in `on_bar()`, and run it through the commands above.

> ⚠️ **Live mode is wired but not yet verified against the real API** (needs credentials + market hours). Two spots are marked with `TODO` and need a first live run to confirm: the symbol→scrip-code mapping (`main.py`, via `master()`) and the raw tick field names (`data/feed.py`, `SharekhanLiveFeed._parse`). **Simulate mode is fully tested.**

---

## Roadmap

- [x] Core backtest engine on free 5-year daily data
- [x] Realistic Indian cost model
- [x] Stock picker (interactive + command-line)
- [x] Walk-forward / out-of-sample analysis (overfitting detector)
- [x] Streamlit dashboard (backtest + walk-forward)
- [x] Live paper-trading engine (validated offline via `--simulate`)
- [x] Build-your-own intraday archive from live ticks
- [x] Wire the dashboard's Live tab to read `storage/paper.db`
- [ ] Finalize `--live` mode against the real Sharekhan API (scrip codes + tick parsing)
- [ ] A *real* strategy (the MA-crossover example is a placeholder that fails the overfit test)
- [ ] More example strategies (RSI mean-reversion, breakout)
- [ ] Support more segments (F&O, currency, commodity)

---

## Built with

- [`shareconnect`](https://github.com/Sharekhan-API/shareconnectpython) — official Sharekhan Python SDK (auth, market data, WebSocket); used by `--live` mode
- [`jugaad-data`](https://github.com/jugaad-py/jugaad-data) — free Indian daily historical data (powers the backtest)
- `pandas`, `numpy` — data crunching
- `pyarrow` — fast local Parquet cache for historical data

- `streamlit` — the dashboard
- `SQLite` — local storage of paper-trading sessions (`storage/paper.db`)
