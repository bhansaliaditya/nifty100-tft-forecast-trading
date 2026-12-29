"""Streamlit dashboard for the Nifty 100 paper-trading system.

Private mode reads live files and asks for DASHBOARD_PASSWORD.
Public mode (`DASHBOARD_PUBLIC=1`) serves the committed snapshot with no password.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from trading.dashboard.auth import access_mode, expected_password, passwords_match, public_mode
from trading.dashboard.loaders import HORIZONS, latest_ranking, load_dashboard, summarize_health_detail, top_and_bottom

PAGES = [
    "Live signals",
    "Paper portfolio",
    "Model leaderboard",
    "Backtest explorer",
    "Live vs. backtest",
    "Model history",
    "Data health",
]


def main() -> None:
    st.set_page_config(page_title="Nifty 100 paper trading", layout="wide")
    mode = access_mode()
    if mode == "locked":
        st.error("Set DASHBOARD_PASSWORD to open the private dashboard, or DASHBOARD_PUBLIC=1 for the read-only demo.")
        st.stop()
    if mode == "private" and not _unlocked():
        st.stop()

    data = load_dashboard(public=public_mode())
    st.sidebar.title("Nifty 100")
    st.sidebar.caption("Paper trading · ₹1,00,000 · MIS long/short")
    if data.mode == "public":
        st.sidebar.info("Public demo. Read-only snapshot of the leaderboard, backtests, and last paper session.")
    else:
        st.sidebar.success("Private dashboard. Live reports and the paper book.")
    page = st.sidebar.radio("Page", PAGES)
    champion = data.champion.get("model", "tft")
    st.sidebar.write(f"Champion: **{champion}**")
    st.sidebar.write(f"Source: `{data.source}`")

    if page == "Live signals":
        _page_signals(data)
    elif page == "Paper portfolio":
        _page_portfolio(data)
    elif page == "Model leaderboard":
        _page_leaderboard(data)
    elif page == "Backtest explorer":
        _page_backtest(data)
    elif page == "Live vs. backtest":
        _page_live_vs_backtest(data)
    elif page == "Model history":
        _page_history(data)
    else:
        _page_health(data)


def _unlocked() -> bool:
    if st.session_state.get("dashboard_ok"):
        return True
    st.title("Private dashboard")
    entered = st.text_input("Password", type="password")
    if st.button("Unlock"):
        if passwords_match(entered, expected_password()):
            st.session_state["dashboard_ok"] = True
            st.rerun()
        st.error("Wrong password.")
    return False


def _page_signals(data) -> None:
    st.title("Live signals")
    st.caption(
        "Predicted log returns until the close. "
        "Bands are ±1.96 historical residual standard deviations from walk-forward TFT errors. "
        "The saved TFT files are point forecasts, not model quantiles."
    )
    if data.signals.empty:
        st.warning("No signals stored yet.")
        return
    horizon = st.selectbox("Horizon", list(HORIZONS), format_func=_horizon_label)
    ranked = latest_ranking(data.signals, horizon, data.bands)
    if ranked.empty:
        st.warning("No rows for this horizon.")
        return
    latest = pd.to_datetime(ranked["timestamp"].iloc[0])
    shown = top_and_bottom(ranked, 5)
    st.write(f"Latest decision: **{latest}** · top 5 and bottom 5 of {len(ranked)} names")
    show = shown.copy()
    if "prediction" in show.columns:
        show["prediction_pct"] = (show["prediction"] * 100).round(3)
        show["low_pct"] = (show["low"] * 100).round(3)
        show["high_pct"] = (show["high"] * 100).round(3)
    if "implied_price" in show.columns:
        show["implied_price"] = show["implied_price"].round(2)
    columns = [c for c in ["rank", "symbol", "prediction_pct", "low_pct", "high_pct", "last_close", "implied_price"] if c in show.columns]
    st.dataframe(show[columns], width="stretch", hide_index=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(x=shown["symbol"], y=shown["prediction"] * 100, name="Predicted return %"))
    if shown["high"].notna().any():
        fig.add_trace(go.Scatter(
            x=shown["symbol"],
            y=shown["high"] * 100,
            mode="markers",
            name="Upper band",
            marker={"size": 6},
        ))
        fig.add_trace(go.Scatter(
            x=shown["symbol"],
            y=shown["low"] * 100,
            mode="markers",
            name="Lower band",
            marker={"size": 6},
        ))
    fig.update_layout(title=f"{_horizon_label(horizon)} ranking", xaxis_title="Symbol", yaxis_title="Predicted return (%)")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Current long/short picks")
    st.caption(
        "A name is eligible only when its forecast clears the 0.5% cost hurdle. "
        "LightGBM and PatchTST skip the hour if either side is empty. "
        "TFT until close can trade longs, shorts, or both."
    )
    picks = data.picks
    if picks.empty:
        st.info("No book at the latest decision. Either side of the 0.5% hurdle was empty.")
        return
    if "horizon" in picks.columns:
        picks = picks.loc[picks["horizon"] == horizon]
    if picks.empty:
        st.info("No book for this horizon at the latest decision.")
        return
    st.dataframe(picks, width="stretch", hide_index=True)


def _page_portfolio(data) -> None:
    st.title("Paper portfolio")
    capital = 100000.0
    realized = 0.0 if data.trades.empty else float(data.trades["net_pnl"].sum())
    costs = 0.0 if data.trades.empty else float(data.trades["cost"].sum())
    open_pos = data.positions
    if not open_pos.empty and "status" in open_pos.columns:
        open_pos = open_pos.loc[open_pos["status"].isin(["open", "pending_entry", "pending_exit"])]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Capital", f"₹{capital:,.0f}")
    c2.metric("Realized P&L", f"₹{realized:,.2f}")
    c3.metric("Costs paid", f"₹{costs:,.2f}")
    c4.metric("Open positions", 0 if open_pos.empty else len(open_pos))

    st.subheader("Open positions")
    if open_pos.empty:
        st.info("The book is flat.")
    else:
        st.dataframe(open_pos, width="stretch", hide_index=True)

    st.subheader("Equity curve")
    equity = _paper_equity(data, capital)
    if equity.empty:
        st.info("No closed paper trades yet.")
    else:
        fig = px.line(equity, x="date", y="equity", title="Paper equity")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Trade log")
    if data.trades.empty:
        st.info("No closed trades.")
    else:
        st.dataframe(data.trades, width="stretch", hide_index=True)
    if not data.orders.empty:
        with st.expander("Orders"):
            st.dataframe(data.orders, width="stretch", hide_index=True)


def _page_leaderboard(data) -> None:
    st.title("Model leaderboard")
    st.caption("Walk-forward months only. The lockbox was scored after TFT was chosen as champion. Champion v1 is the pre-lockbox fit; each lockbox month also scores a retrained challenger.")
    if data.leaderboard.empty:
        st.warning("Leaderboard file is missing.")
        return
    horizon = st.selectbox("Horizon", ["until_close", "both"], format_func=_horizon_label)
    table = data.leaderboard.loc[data.leaderboard["horizon"] == horizon].copy()
    metric_cols = ["model", "ic", "rank_ic", "hit_rate", "sharpe", "max_drawdown", "turnover", "pnl", "costs", "n_trades"]
    st.dataframe(table[[c for c in metric_cols if c in table.columns]], width="stretch", hide_index=True)
    if not table.empty and "pnl" in table.columns:
        fig = px.bar(table, x="model", y="pnl", title="Net P&L after costs")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Noise check")
    st.caption("Paired t-test on monthly P&L. `distinguishable` is true when p < 0.05.")
    noise = data.noise
    if not noise.empty and "horizon" in noise.columns:
        noise = noise.loc[noise["horizon"] == horizon]
    st.dataframe(noise, width="stretch", hide_index=True)

    st.subheader("Lockbox")
    sequential = data.champion.get("sequential_lockbox_pnl")
    if sequential is not None:
        st.write(
            f"Lockbox P&L **₹{float(sequential):,.2f}** · "
            f"Sharpe {float(data.champion.get('sequential_lockbox_sharpe', 0)):.2f} · "
            "monthly winner after costs"
        )
        if not data.comparison.empty:
            months = data.comparison.loc[data.comparison["month"].astype(str) != "lockbox", ["month", "model_used", "sequential_pnl", "costs", "sharpe"]].copy()
        else:
            months = data.lockbox
        st.dataframe(months, width="stretch", hide_index=True)
    elif data.champion:
        st.write(
            f"Lockbox P&L **₹{float(data.champion.get('lockbox_pnl', 0)):,.2f}** · "
            f"costs ₹{float(data.champion.get('lockbox_costs', 0)):,.2f}"
        )
        st.dataframe(data.lockbox, width="stretch", hide_index=True)
    else:
        st.dataframe(data.lockbox, width="stretch", hide_index=True)
    if not data.comparison.empty:
        st.subheader("Champion vs monthly challenger")
        st.caption("The sequential book keeps champion v1 unless that lockbox month's challenger has higher net P&L after costs.")
        st.dataframe(data.comparison, width="stretch", hide_index=True)


def _page_backtest(data) -> None:
    st.title("Backtest explorer")
    if data.equity.empty:
        st.warning("No equity curve is available.")
        return
    models = sorted(data.equity["model"].dropna().unique())
    horizons = ["both"] + [h for h in HORIZONS if h in set(data.equity.get("horizon", []))]
    chosen_models = st.multiselect("Models", models, default=models)
    horizon = st.selectbox("Horizon", horizons, format_func=_horizon_label)
    curve = data.equity.loc[
        data.equity["model"].isin(chosen_models) & (data.equity["horizon"] == horizon)
    ].copy()
    fig = go.Figure()
    for model, group in curve.groupby("model"):
        ordered = group.sort_values("date")
        fig.add_trace(go.Scatter(x=pd.to_datetime(ordered["date"]), y=ordered["equity"], name=str(model), mode="lines"))
    if not data.nifty.empty:
        fig.add_trace(go.Scatter(
            x=pd.to_datetime(data.nifty["date"]),
            y=data.nifty["equity"],
            name="Nifty 50 buy-and-hold",
            mode="lines",
            line={"dash": "dash"},
        ))
    fig.update_layout(title="Equity after costs vs Nifty 50", yaxis_title="Equity (₹)")
    st.plotly_chart(fig, width="stretch")

    if not data.windows.empty:
        st.subheader("Test windows")
        windows = data.windows.copy()
        if horizon != "both":
            windows = windows.loc[windows["horizon"] == horizon]
        model = st.selectbox("Window table model", sorted(windows["model"].unique()) if not windows.empty else models)
        shown = windows.loc[windows["model"] == model] if not windows.empty else windows
        st.dataframe(shown, width="stretch", hide_index=True)


def _page_live_vs_backtest(data) -> None:
    st.title("Live vs. backtest")
    st.caption("Each finished session compares paper P&L with a replay of the same day's signals through the backtester.")
    if data.daily_pnl.empty:
        st.warning("No live-versus-backtest rows yet.")
        return
    st.dataframe(data.daily_pnl, width="stretch", hide_index=True)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=data.daily_pnl["session"], y=data.daily_pnl["live_pnl"], name="Live paper"))
    fig.add_trace(go.Bar(x=data.daily_pnl["session"], y=data.daily_pnl["backtest_pnl"], name="Backtest replay"))
    fig.update_layout(barmode="group", title="Daily P&L", yaxis_title="₹")
    st.plotly_chart(fig, width="stretch")
    gap = float(data.daily_pnl["gap"].sum()) if "gap" in data.daily_pnl.columns else 0.0
    st.metric("Total live − backtest gap", f"₹{gap:,.2f}")


def _page_history(data) -> None:
    st.title("Model history")
    champion = data.champion
    st.write(f"Current champion: **{champion.get('name', champion.get('model', 'tft'))}** ({champion.get('model', 'tft')})")
    if champion:
        st.json({k: champion[k] for k in champion if k != "walk_forward"})
    st.subheader("Retrain decisions")
    if data.retrains.empty:
        st.info("No retrain decision recorded yet.")
    else:
        st.dataframe(data.retrains, width="stretch", hide_index=True)
        if "reason" in data.retrains.columns:
            for row in data.retrains.itertuples(index=False):
                st.write(f"- {getattr(row, 'decided_at', '')}: {row.reason}")
    st.subheader("Registry")
    if data.registry.empty:
        st.info("The registry is empty. Champion v1 is still the live model.")
    else:
        st.dataframe(data.registry, width="stretch", hide_index=True)


def _page_health(data) -> None:
    st.title("Data health")
    if not data.coverage.empty:
        last = pd.to_datetime(data.coverage["last_bar"]).max()
        st.metric("Last stored bar", str(last))
        incomplete = data.coverage
        if "last_session_bars" in incomplete.columns and "expected_session_bars" in incomplete.columns:
            incomplete = incomplete.loc[incomplete["last_session_bars"] < incomplete["expected_session_bars"]]
            st.write(f"Instruments short of a full last session: **{len(incomplete)}**")
        st.dataframe(data.coverage, width="stretch", hide_index=True)
    else:
        st.warning("No bar coverage snapshot.")

    st.subheader("Latest health check")
    if data.health.empty:
        st.info("No health row stored.")
    else:
        latest = data.health.iloc[-1]
        st.write(f"{latest.get('checked_at', '')} · **{latest.get('status', '')}**")
        summary = summarize_health_detail(str(latest.get("detail", "")))
        st.write(f"Fetch errors: {summary['n_fetch_errors']}")
        if summary["sample_errors"]:
            st.dataframe(pd.DataFrame(summary["sample_errors"], columns=["symbol", "error"]), hide_index=True)
        if summary["missing_weights"]:
            st.write("Missing weights:", summary["missing_weights"])

    st.subheader("Hour runs")
    if data.hour_runs.empty:
        st.info("No hour runs stored.")
    else:
        st.dataframe(data.hour_runs, width="stretch", hide_index=True)

    st.subheader("Quality report")
    st.caption("The stored quality report is from the last full validation. Live bar coverage above is the current last timestamp.")
    if data.quality.empty:
        st.info("No quality report.")
        return
    if "status" in data.quality.columns:
        st.write(data.quality["status"].value_counts().to_dict())
        failed = data.quality.loc[data.quality["status"] != "ok"]
        st.dataframe(failed if not failed.empty else data.quality, width="stretch", hide_index=True)
    else:
        st.dataframe(data.quality, width="stretch", hide_index=True)


def _paper_equity(data, capital: float) -> pd.DataFrame:
    if not data.daily_pnl.empty and "live_pnl" in data.daily_pnl.columns:
        work = data.daily_pnl.sort_values("session")
        equity = capital + work["live_pnl"].cumsum()
        return pd.DataFrame({"date": work["session"], "equity": equity})
    if data.trades.empty:
        return pd.DataFrame()
    work = data.trades.copy()
    work["date"] = pd.to_datetime(work["exit_time"]).dt.date.astype(str)
    daily = work.groupby("date", as_index=False)["net_pnl"].sum()
    daily["equity"] = capital + daily["net_pnl"].cumsum()
    return daily


def _horizon_label(value: str) -> str:
    return {"until_close": "Until close", "both": "Until close"}.get(value, value)


if __name__ == "__main__":
    main()
