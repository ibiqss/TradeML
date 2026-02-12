# -*- coding: utf-8 -*-
"""
Backtest Results page — equity curve, metrics, daily PnL, exit reasons, params.
"""
import streamlit as st

from dashboard.data_loader import load_optimization_results, load_backtest_trades
from dashboard.components.metrics import hero_metric, param_table
from dashboard.components.charts import (
    equity_curve, daily_pnl_bars, exit_reason_donut, side_stats_table,
)


def render():
    """Render the Backtest Results page."""
    opt = load_optimization_results()
    df = load_backtest_trades()

    if opt is None:
        st.warning("optimization_results.json bulunamadı")
        return

    m = opt.get("metrics", {})
    params = opt.get("best_params", {})

    # ── Hero: asymmetric layout — big PnL left, metrics right ──
    col_hero, _, col_stats = st.columns([1.8, 0.1, 3])

    with col_hero:
        st.markdown("# Backtest<br>Results", unsafe_allow_html=True)
        pnl_val = m.get("total_pnl_pct", 0)
        sign = "+" if pnl_val >= 0 else ""
        color = "#10b981" if pnl_val >= 0 else "#f87171"
        hero_metric("Total Return", f"{sign}{pnl_val:,.0f}%", color=color)

    with col_stats:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Win Rate", f"{m.get('win_rate', 0):.1f}%")
        c2.metric("Drawdown", f"{m.get('max_drawdown', 0):.2f}%")
        c3.metric("Trades", f"{m.get('total_trades', 0):,}")
        c4.metric("Sharpe", f"{m.get('sharpe_ratio', 0):.2f}")
        c5.metric("Profit Factor", f"{m.get('profit_factor', 0):.2f}")

    if df.empty:
        return

    st.markdown("")

    # ── Equity Curve — full width ──
    st.markdown("### Equity Curve")
    equity_curve(df)

    # ── Middle: Daily PnL (2.5) + Exit Reasons (1) — asymmetric ──
    col_daily, col_exits = st.columns([2.5, 1])

    with col_daily:
        st.markdown("### Daily P&L")
        daily_pnl_bars(df)

    with col_exits:
        st.markdown("### Exit Reasons")
        exit_reason_donut(df)

    # ── Bottom: LONG vs SHORT + Params ──
    col_side, col_params = st.columns([1, 2])

    with col_side:
        st.markdown("### LONG vs SHORT")
        side_stats_table(df)

    with col_params:
        st.markdown("### Optimized Parameters")
        param_table(params)
