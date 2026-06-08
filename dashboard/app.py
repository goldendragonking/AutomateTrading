"""
The web dashboard.

A point-and-click front end for everything the platform does so far:
  • Backtest tab      — pick stocks, run, see equity curves + scorecards.
  • Walk-forward tab  — run the overfitting check, see the honest verdict.
  • Live tab          — placeholder until the paper-trading engine is wired in.

Run it with:
    streamlit run dashboard/app.py

(It uses the same free daily data and engine as the command-line tools, so no
Sharekhan credentials are needed.)
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the project root importable when Streamlit runs this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from data.historical import eod_fetcher
from data import yf_panel
from backtest.engine import simulate, load_watchlist, load_watchlist_sectors
from backtest.portfolio_backtest import run_portfolio
from backtest.alpha_backtest import run_alpha_backtest
from backtest.costs import CostModel, Product
from backtest.metrics import summarize
from strategies.examples.ma_crossover import MACrossover
from strategies.margrabe import margrabe_alpha
from analysis.walkforward import walk_forward, _verdict
from storage import db


st.set_page_config(page_title="Algo Research Platform", page_icon="📈", layout="wide")


@st.cache_data(show_spinner=False)
def get_data(symbol: str, years: int) -> pd.DataFrame:
    """Cached so flipping between tabs doesn't re-download."""
    return eod_fetcher.fetch(symbol, years=years)


@st.cache_data(show_spinner="Downloading the basket from yfinance…")
def get_panel(universe_key: str, years: int):
    """Cached yfinance price panel for the cross-sectional alpha (basket of stocks)."""
    if universe_key == "watchlist":
        syms = load_watchlist()
        sectors = load_watchlist_sectors()
        smap = {s: sectors.get(s, "Other") for s in syms}
        return yf_panel.load_panel(symbols=syms, years=years, sector_map=smap)
    return yf_panel.load_panel(symbols=None, years=years)   # full Nifty-50 universe


# ── Sidebar: choose what to test ────────────────────────────────────────────────
st.sidebar.title("📈 Algo Research")
st.sidebar.caption("Paper-trading & strategy research. **No real orders, ever.**")

watchlist = load_watchlist()
symbols = st.sidebar.multiselect(
    "Stocks to test", options=watchlist, default=watchlist[:3],
    help="Edit config/watchlist.txt to change the choices.",
)
custom = st.sidebar.text_input("...or add symbols (comma-separated)", "")
if custom.strip():
    symbols = symbols + [s.strip().upper() for s in custom.split(",") if s.strip()]

years = st.sidebar.slider("Years of history", 1, 5, 5)
capital = st.sidebar.number_input("Total capital (Rs)", 50_000, 50_000_000, 1_000_000, step=50_000,
                                  help="One shared pool for the whole portfolio.")
max_weight = st.sidebar.slider("Max % of capital per stock", 5, 100, 10,
                               help="No single stock gets more than this share at entry.") / 100
product = st.sidebar.selectbox("Product", ["DELIVERY", "INTRADAY"])

st.sidebar.markdown("**Strategy: MA crossover**")
fast = st.sidebar.number_input("Fast MA", 2, 100, 20)
slow = st.sidebar.number_input("Slow MA", 5, 300, 50)

costs = CostModel(product=Product(product))


# ── Tabs ────────────────────────────────────────────────────────────────────────
tab_alpha, tab_bt, tab_wf, tab_live = st.tabs(
    ["🧮 Margrabe Alpha", "🧪 Backtest (MA)", "🔬 Walk-forward", "📡 Live"])


with tab_alpha:
    st.subheader("Margrabe cross-sectional alpha · yfinance")
    st.caption(
        "A WorldQuant-style **long/short book over a basket**: each day it ranks every "
        "stock and holds a (dollar-neutral) book — not one-stock buy/sell. Implemented "
        "verbatim from the expression, including the `jp` jump filter that only fires on a "
        "single-day move of **≥ +12.2%** — so the *literal* book is near-flat on large caps. "
        "Turn on the **sizing overlay** to deploy real capital on the signal days and see the "
        "strategy's actual dynamics."
    )

    a = st.columns(4)
    universe_key = a[0].selectbox("Universe", ["nifty50", "watchlist"],
                                  help="nifty50 = built-in 50-name basket; watchlist = config/watchlist.txt.")
    neutralize = a[1].selectbox("Neutralization", ["market", "sector", "none"],
                                help="market = dollar-neutral (demean); sector = neutral within each sector.")
    jump_power = a[2].slider("Jump power (literal = 6)", 2, 24, 6,
                             help="(1+returns)^p ≥ 2 → trade. Higher p triggers on smaller moves.")
    decay = a[3].slider("Decay window (literal = 120)", 20, 250, 120)

    b = st.columns([1, 1, 2])
    use_overlay = b[0].checkbox("Sizing overlay", value=False,
                                help="Deploy a fixed gross on signal days. Off (default) = the literal (tiny) exposure.")
    book = b[1].slider("Book gross on signal days", 0.25, 2.0, 1.0, 0.25, disabled=not use_overlay)
    thr = (2 ** (1 / jump_power) - 1) * 100
    b[2].caption(f"Sidebar: **{years}y · ₹{capital:,.0f} · {product}**. "
                 f"Jump threshold at p={jump_power}: **{thr:.1f}%/day**.")

    if st.button("Run alpha backtest", type="primary", key="run_alpha"):
        with st.spinner("Computing the alpha and running the book…"):
            panel, sectors, meta = get_panel(universe_key, years)
            alpha = margrabe_alpha(panel, sectors, jump_power=jump_power, decay=decay)
            res = run_alpha_backtest(alpha, panel, costs=costs, capital=capital,
                                     neutralization=neutralize, sectors=sectors,
                                     book_size=(book if use_overlay else None))
        m, d = res.metrics, res.diagnostics

        st.caption(f"{meta['n_stocks']} stocks · {meta['start']} → {meta['end']} · "
                   f"live from {d['live_start']} (after a {d['warmup_days']}-day warmup) · "
                   f"costs ≈ {d['buy_cost_bps']}/{d['sell_cost_bps']} bps."
                   + (f"  ⚠️ Dropped (no yfinance data): {', '.join(meta['dropped'])}." if meta["dropped"] else ""))

        if not d["ever_active"] or m["avg_gross_exposure"] < 0.05:
            st.info("The **literal** alpha barely deploys here: `jp` only fires on a single-day move of "
                    "**≥ +12.2%**, and `ts_decay_linear(120)` averages that sparse signal down to "
                    f"**~{m['avg_gross_exposure']:.1%} gross**, so the book sits essentially flat. This is the "
                    "faithful output, not a bug — turn on the **Sizing overlay** (or raise **Jump power**) to "
                    "deploy capital on the signal days and see the dynamics.")

        r1 = st.columns(4)
        r1[0].metric("Total return", f"{m['return_pct']:+.2f}%", f"₹{m['net_pnl']:,.0f}")
        r1[1].metric("CAGR", f"{m['cagr_pct']:+.2f}%")
        r1[2].metric("Sharpe", m["sharpe"], f"Sortino {m['sortino']}", delta_color="off")
        r1[3].metric("Max drawdown", f"{m['max_drawdown_pct']}%", f"Calmar {m['calmar']}", delta_color="off")
        r2 = st.columns(4)
        r2[0].metric("Active days", f"{m['active_days_pct']}%", help="Days the book actually holds a position.")
        r2[1].metric("Avg gross / net", f"{m['avg_gross_exposure']} / {m['avg_net_exposure']}")
        r2[2].metric("Ann. turnover", f"{m['ann_turnover_x']}×")
        r2[3].metric("Ann. volatility", f"{m['ann_vol_pct']}%")

        st.markdown(f"#### 📈 Equity — started ₹{capital:,.0f}")
        st.line_chart(res.equity.rename("equity (₹)"), height=280)

        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Drawdown (%)**")
            st.area_chart((res.drawdown * 100).rename("drawdown %"), height=200)
        with g2:
            st.markdown("**Exposure (gross & net)**")
            st.line_chart(pd.DataFrame({"gross": res.gross_exposure, "net": res.net_exposure}), height=200)

        h1, h2 = st.columns([3, 2])
        with h1:
            st.markdown("**Top P&L contributors (₹, whole period)**")
            contrib = res.contributions[res.contributions != 0]
            top = pd.concat([contrib.head(8), contrib.tail(8)])
            top = top[~top.index.duplicated()]      # de-overlap when < 16 contributors
            if len(top):
                st.bar_chart(top, height=260)
            else:
                st.caption("No attributed P&L — the book stayed flat.")
        with h2:
            st.markdown("**Latest book**")
            if res.book.empty:
                st.caption("Flat on the last day — no open positions right now.")
            else:
                st.dataframe(res.book.round(4), use_container_width=True, height=260)

        with st.expander("Diagnostics & settings"):
            st.json({**d, "neutralization": neutralize, "jump_power": jump_power,
                     "book_size": (book if use_overlay else None),
                     "hit_rate_pct": m["hit_rate_pct"], "best_day_pct": m["best_day_pct"],
                     "worst_day_pct": m["worst_day_pct"], "live_days": m["live_days"]})


with tab_bt:
    st.subheader("Portfolio backtest — one shared capital pool")
    st.caption(f"All selected stocks share ₹{capital:,.0f}, capped at {int(max_weight*100)}% per stock. "
               "Looks good here? Confirm it in the Walk-forward tab before believing it.")

    if not symbols:
        st.info("Pick at least one stock in the sidebar.")
    elif st.button("Run backtest", type="primary"):
        if fast >= slow:
            st.error("Fast MA must be smaller than Slow MA.")
        else:
            res = run_portfolio(symbols, lambda: MACrossover(fast, slow), costs,
                                capital, max_weight=max_weight, years=years)
            if res.get("error"):
                st.warning(res["error"])
            else:
                trades = res["trades"]
                curve = res["equity_curve"]
                m = summarize(trades, curve, capital)

                st.markdown(f"### Portfolio  ·  {m.get('years', 0)} yrs  ·  "
                            f"{len(res['symbols_used'])} stocks  ·  max {int(max_weight*100)}% per name")

                if m.get("trades", 0) == 0:
                    st.info("No trades generated for these settings.")
                else:
                    # Row 1 — whole period
                    a1, a2, a3, a4 = st.columns(4)
                    a1.metric("Net P&L (total)", f"₹{m['net_pnl']:,.0f}", f"{m['return_pct']:+.1f}%")
                    a2.metric("Turnover (total)", f"₹{m['turnover']:,.0f}")
                    a3.metric("Profit factor", m["profit_factor"])
                    a4.metric("Max drawdown", f"{m['max_drawdown_pct']}%")
                    # Row 2 — annualised
                    b1, b2, b3, b4 = st.columns(4)
                    b1.metric("CAGR (annual)", f"{m['cagr_pct']:+.2f}%")
                    b2.metric("P&L / year", f"₹{m['annualised_pnl']:,.0f}")
                    b3.metric("Turnover / year", f"₹{m['annualised_turnover']:,.0f}")
                    b4.metric("Sharpe (annual)", m["sharpe"])

                    # THE chart: one shared portfolio's value each day.
                    pv = pd.Series(curve, index=pd.to_datetime(res["equity_index"]))
                    st.markdown(f"### 📈 Portfolio value, daily  (started with ₹{capital:,.0f})")
                    st.caption("Total worth each day = idle cash + market value of every stock held that day.")
                    st.line_chart(pv.rename("portfolio value"), height=300)

                    st.markdown("**Per-stock contribution to portfolio P&L**")
                    ps = pd.DataFrame(res["per_symbol"])
                    st.dataframe(ps, use_container_width=True, hide_index=True)

                    with st.expander(f"All {len(trades)} trades"):
                        st.dataframe(pd.DataFrame([t.__dict__ for t in trades]),
                                     use_container_width=True, hide_index=True)


with tab_wf:
    st.subheader("Walk-forward analysis — the overfitting check")
    st.caption("Optimizes on past data, then tests on data it never saw. The out-of-sample number is the one to trust.")
    folds = st.slider("Folds", 2, 6, 4, help="More folds = more out-of-sample windows, but each is shorter.")

    if not symbols:
        st.info("Pick at least one stock in the sidebar.")
    elif st.button("Run walk-forward", type="primary"):
        for sym in symbols:
            try:
                r = walk_forward(sym, costs, years, capital, folds)
            except Exception as e:
                st.warning(f"{sym}: skipped ({e})")
                continue

            st.markdown(f"### {sym}")
            if r.get("error"):
                st.info(r["error"])
                continue

            c1, c2, c3 = st.columns(3)
            c1.metric("In-sample P&L", f"₹{r['is_total_pnl']:,.0f}")
            c2.metric("Out-of-sample P&L", f"₹{r['oos_total_pnl']:,.0f}", help="The trustworthy number.")
            c3.metric("Walk-forward efficiency", r["walk_forward_efficiency"], help="OOS / IS. Closer to 1 = edge generalizes.")

            verdict = _verdict(r["walk_forward_efficiency"], r["oos_total_pnl"])
            if verdict.startswith("PROMISING"):
                st.success(verdict)
            elif verdict.startswith("SUSPECT"):
                st.warning(verdict)
            else:
                st.error(verdict)

            folds_df = pd.DataFrame(r["folds"])
            st.dataframe(folds_df, use_container_width=True)
            if not folds_df.empty:
                st.bar_chart(folds_df.set_index("fold")[["is_pnl", "oos_pnl"]], height=220)


with tab_live:
    st.subheader("Paper-trading monitor")
    st.caption(
        "Reads the latest session from `storage/paper.db` — written by "
        "`python main.py --simulate ...` or `--live ...`. **Simulated money only.**"
    )

    top = st.columns([1, 1, 4])
    if top[0].button("🔄 Refresh"):
        st.rerun()
    auto = top[1].checkbox("Auto (5s)", value=False)

    if not db.has_data():
        st.info(
            "No paper-trading data yet. Start a session, e.g.:\n\n"
            "```\npython main.py --simulate --symbols SBIN,TCS --years 2\n```"
        )
    else:
        s = db.live_summary()
        equity = db.read_equity()
        fills = db.read_fills()

        start_eq = float(equity["value"].iloc[0]) if not equity.empty else 0.0
        total_pnl = s["last_equity"] - start_eq
        pct = (total_pnl / start_eq * 100) if start_eq else 0.0

        m = st.columns(4)
        m[0].metric("Equity", f"₹{s['last_equity']:,.0f}", f"{pct:+.1f}%")
        m[1].metric("Realized P&L", f"₹{s['realized_pnl']:,.0f}")
        m[2].metric("Fills", s["fills"])
        m[3].metric("Open positions", len(s["open_positions"]))

        if s["open_positions"]:
            st.write("**Open positions:** " +
                     ", ".join(f"{sym} ×{qty}" for sym, qty in s["open_positions"].items()))

        if not equity.empty:
            st.markdown("**Equity curve**")
            eq = equity.copy()
            eq["ts"] = pd.to_datetime(eq["ts"], errors="coerce")
            st.line_chart(eq.set_index("ts")["value"], height=240)

        if not fills.empty:
            st.markdown("**Trade log** (most recent first)")
            st.dataframe(fills.iloc[::-1], use_container_width=True, height=320)

    if auto:
        import time
        time.sleep(5)
        st.rerun()
