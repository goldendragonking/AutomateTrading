# Margrabe cross-sectional alpha — backtester

A clean, cross-sectional (long/short over a basket) backtester for this WorldQuant-BRAIN-style
alpha, on **yfinance** data. It slots into the existing platform (same panel convention as
`strategies/alpha_ops.py`, same Indian `backtest/costs.py`, same `backtest/metrics.py`).

```text
e = 2.71828;  q = dividend;
S1 = high - low;            S2 = ts_delay(S1, 2);   T = 250;
sigma = ts_std_dev(S1, T);
d1 = log(S1/S2) + (q + sigma^2/2)*T/sigma*sqrt(T);
d2 = d1 - sigma*sqrt(T);
Margrabe = e^(-q*T)*S1*rank(d1) - e^(-q*T)*S2*rank(d2);
a = -group_backfill(scale(Margrabe), market, 20);
cp = (1 + returns)^6 - 1;   jp = if_else(cp >= 1, 1, 0);
ts_decay_linear(trade_when(volume > ts_mean(volume, 22), a*jp, -1), 120)
```

This is **not** a one-stock buy/sell rule — every day it scores the whole cross-section
(`rank`, `scale`, `group_backfill`) and holds a dollar-neutral book, so it runs through the
new cross-sectional engine, not `backtest/engine.py`.

## Run it

```bash
# Command line (Nifty-50, 5y; prints a scorecard, saves chart + CSVs to output/)
python -m backtest.run_margrabe
python -m backtest.run_margrabe --book-size 1.0 --neutralize market   # deploy real capital
python -m backtest.run_margrabe --universe watchlist --product INTRADAY --years 5
python -m backtest.run_margrabe --jump-power 10 --refresh             # relax filter, re-download

# Dashboard (new "🧮 Margrabe Alpha" tab)
streamlit run dashboard/app.py
```

## What's where

| File | Role |
|------|------|
| `data/yf_panel.py` | yfinance → `{open,high,low,close,volume,returns,dividend}` panels + `market` sector map (Nifty-50 universe). Disk-cached under `output/cache/`. |
| `strategies/alpha_ops.py` | Operators — extended with `ts_std_dev`, `rank`, `log/sqrt/power`, `if_else`, `trade_when`, `group_backfill`. |
| `strategies/margrabe.py` | The alpha, transcribed verbatim. |
| `backtest/alpha_backtest.py` | The cross-sectional engine: weights → causal P&L (no look-ahead) → Indian costs → metrics. |
| `backtest/run_margrabe.py` | Headless CLI runner (scorecard + `output/` artifacts). |
| `dashboard/app.py` | New interactive tab. |

## Faithful-reading notes (kept literal on purpose)

- **`d1` tail** `(q + σ²/2)*T/σ*sqrt(T)` is evaluated **left-to-right** = `(q+σ²/2)·T·√T / σ`,
  **not** the textbook Black–Scholes `…/(σ√T)`.
- **`returns`** is the 1-day return, so `jp` only fires when `(1+r)^6 ≥ 2`, i.e. a single-day
  move of **≥ 2^(1/6)−1 ≈ +12.2%**. On large caps that's rare → the literal book is near-flat.
- **`dividend`** is the raw per-share amount (0 most days); on an ex-div day `e^(−q·T)` collapses
  for that name — literal to the formula.
- **`group_backfill`** is approximated: a NaN is filled with its sector's cross-sectional mean,
  carried up to `d` days. **`market`** = sector (see `data/yf_panel.py`).

## Honest results (Nifty-50, 5y → 3.45 live yrs, market-neutral, DELIVERY costs)

| Mode | Active days | Avg gross | Total | CAGR | Sharpe | Max DD |
|------|------------:|----------:|------:|-----:|-------:|-------:|
| **Literal** (as written) | 35.5% | 0.004 | −0.01% | −0.00% | −0.01 | 0.4% |
| **+ sizing overlay** (`--book-size 1.0`) | 34.3% | 0.343 | +4.22% | +1.21% | 0.16 | 34.2% |

The literal alpha barely deploys capital — `ts_decay_linear(120)` averages the sparse,
jump-gated signal down to ~0.4% gross, so it sits essentially flat. That is the true output of
the expression, not a bug. The **sizing overlay** (off by default) scales the book to a fixed
gross on genuine-signal days (and flattens decay-tail dust) so you can actually *see* the
strategy's dynamics; it is a position-sizing choice layered on top, not part of the alpha.

The engine reports `active_days %` and gross/net exposure prominently precisely so a mostly-flat
strategy can't masquerade as fully invested.

## Caveats

- `LTIM` and `TATAMOTORS` are dropped when Yahoo 404s them (ticker churn) — reported, not fatal.
- Warmup ≈ 250 (`sigma`) + 120 (`decay`) ≈ **368 trading days (~1.5 yr)**; metrics are scored
  only on the live window after that.
- Costs reuse the platform's Indian `CostModel` (STT/exchange/SEBI/stamp/GST + slippage),
  applied per buy/sell leg on daily turnover.
