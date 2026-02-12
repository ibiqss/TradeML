# -*- coding: utf-8 -*-
"""
Deep Analysis page — filters, PnL scatter, drawdown, loss analysis panel.
Integrates trade_visualizer.html features: hourly heatmap, streak analysis,
recovery rate, worst trades, exit reason breakdown.
"""
import pandas as pd
import streamlit as st

from dashboard.data_loader import load_backtest_trades
from dashboard.components.charts import (
    pnl_scatter, drawdown_chart, hourly_heatmap, streak_analysis,
    reason_stats_table,
)


def render():
    """Render the Deep Analysis page."""
    df = load_backtest_trades()

    if df.empty:
        st.warning("Trade verisi bulunamadı")
        return

    st.markdown("# Deep Analysis")

    # ── Filters ──
    filtered = _render_filters(df)
    _render_summary_stats(filtered)
    st.markdown("")

    # ── Charts: PnL scatter + Drawdown (asymmetric) ──
    col_l, col_r = st.columns([1.6, 1])

    with col_l:
        st.markdown("### Return Distribution")
        pnl_scatter(filtered)

    with col_r:
        st.markdown("### Drawdown")
        drawdown_chart(filtered)

    # ── Exit reason stats ──
    st.markdown("### Performance by Exit Reason")
    reason_stats_table(filtered)

    # ── Loss Analysis Panel (from trade_visualizer) ──
    st.markdown("---")
    _render_loss_analysis(filtered)

    # ── Best / Worst trades ──
    _render_best_worst(filtered)

    # ── Full log ──
    with st.expander("📋 Full Trade Log", expanded=False):
        st.dataframe(
            filtered[["entry_time", "exit_time", "side", "entry_price",
                       "exit_price", "pnl", "pnl_pct", "reason", "capital_after"
                       ]].sort_index(ascending=False),
            use_container_width=True, hide_index=True, height=500,
        )


def _render_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Render filter controls and return filtered DataFrame."""
    f1, f2, f3 = st.columns([1, 1, 2])
    with f1:
        side_filter = st.multiselect(
            "Side", df["side"].unique().tolist(),
            default=df["side"].unique().tolist(),
        )
    with f2:
        reason_filter = st.multiselect(
            "Exit Reason", df["reason"].unique().tolist(),
            default=df["reason"].unique().tolist(),
        )
    with f3:
        date_range = st.date_input(
            "Period",
            value=(df["entry_time"].min().date(), df["entry_time"].max().date()),
        )

    mask = df["side"].isin(side_filter) & df["reason"].isin(reason_filter)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        mask = mask & (
            df["entry_time"].dt.date >= date_range[0]
        ) & (
            df["entry_time"].dt.date <= date_range[1]
        )

    return df[mask].copy()


def _render_summary_stats(df: pd.DataFrame) -> None:
    """Render filtered summary metrics."""
    n = len(df)
    total = df["pnl"].sum()
    wins = (df["pnl"] > 0).sum()
    wr = wins / n * 100 if n > 0 else 0
    avg_ret = df["pnl_pct_num"].mean() if n > 0 else 0
    avg_dur = df["duration_min"].mean() if n > 0 else 0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("PnL", f"${total:,.0f}")
    c2.metric("Win Rate", f"{wr:.1f}%")
    c3.metric("Avg Return", f"{avg_ret:.2f}%")
    c4.metric("Avg Duration", f"{avg_dur:.0f}m")
    c5.metric("Trades", f"{n:,}")


def _render_loss_analysis(df: pd.DataFrame) -> None:
    """Loss analysis panel — hourly heatmap, streaks, recovery rate, worst trades."""
    losses = df[df["pnl"] < 0]
    wins = df[df["pnl"] > 0]

    if losses.empty:
        st.success("🎉 Filtre sonucunda kayıp yok!")
        return

    total_loss = losses["pnl"].sum()
    avg_loss = total_loss / len(losses)

    # Recovery rate (loss followed by win)
    recovered = 0
    sorted_df = df.sort_values("entry_time")
    pnl_list = sorted_df["pnl"].tolist()
    for i in range(len(pnl_list) - 1):
        if pnl_list[i] < 0 and pnl_list[i + 1] > 0:
            recovered += 1
    recovery_rate = recovered / len(losses) * 100 if len(losses) > 0 else 0

    st.markdown(
        f"### 📊 Loss Analysis — {len(losses)} Kayıp Trade"
    )
    st.markdown(
        f'<div style="color:#a1a1aa;font-size:0.85rem;margin-bottom:16px;">'
        f'Total Loss: <b style="color:#f87171;">${total_loss:,.0f}</b> · '
        f'Avg: <b style="color:#f87171;">${avg_loss:,.1f}</b> · '
        f'Recovery: <b style="color:#10b981;">{recovered}/{len(losses)} '
        f'({recovery_rate:.0f}%)</b></div>',
        unsafe_allow_html=True,
    )

    # Tabs for loss analysis sections
    tab_heatmap, tab_streaks, tab_worst = st.tabs([
        "🕐 Hourly Heatmap", "🔥 Streaks", "💀 Worst Trades"
    ])

    with tab_heatmap:
        st.markdown("##### Loss Distribution by Hour (UTC)")
        hourly_heatmap(df)

    with tab_streaks:
        st.markdown("##### Win/Loss Streak Analysis")
        streak_analysis(df)

    with tab_worst:
        st.markdown("##### Top 10 Worst Trades")
        worst = losses.nsmallest(10, "pnl")[[
            "entry_time", "side", "entry_price", "exit_price",
            "pnl", "pnl_pct", "reason",
        ]].copy()
        # Add % move against
        worst["move_against"] = (
            (worst["exit_price"] - worst["entry_price"]).abs()
            / worst["entry_price"] * 100
        ).round(2)
        worst["move_against"] = worst["move_against"].map(lambda x: f"{x:.2f}%")
        st.dataframe(worst, use_container_width=True, hide_index=True)


def _render_best_worst(df: pd.DataFrame) -> None:
    """Best and worst trades side by side."""
    show = ["entry_time", "side", "pnl", "pnl_pct", "reason"]
    col_best, col_worst = st.columns(2)

    with col_best:
        st.markdown("### 🏆 Top 10 Trades")
        st.dataframe(
            df.nlargest(10, "pnl")[show],
            use_container_width=True, hide_index=True,
        )

    with col_worst:
        st.markdown("### 💀 Bottom 10 Trades")
        st.dataframe(
            df.nsmallest(10, "pnl")[show],
            use_container_width=True, hide_index=True,
        )
