# -*- coding: utf-8 -*-
"""
Live Performance page — balance, open position, trades, pulsing LIVE badge.
"""
import streamlit as st
import plotly.graph_objects as go

from ..config import CHART_LAYOUT, EMERALD
from ..data_loader import load_optimization_results, load_live_trades
from ..components.metrics import param_table


def render():
    """Render the Live Performance page."""
    st.markdown("# Live Trading")
    st.markdown('<span class="badge-live">LIVE</span>', unsafe_allow_html=True)
    st.markdown("")

    df = load_live_trades()

    if df.empty:
        _render_empty_state()
        return

    _render_stats(df)
    st.markdown("---")
    _render_equity(df)
    _render_recent_trades(df)


def _render_empty_state():
    """Show placeholder when no live trades exist."""
    st.markdown(
        '<div style="text-align:center;padding:80px 0;">'
        '<p style="font-size:3rem;margin:0;">⏳</p>'
        '<p style="color:#71717a;font-size:1rem;margin-top:12px;">'
        'Bot henüz çalışmıyor veya trade geçmişi yok.</p>'
        '<p style="color:#52525b;font-size:0.82rem;margin-top:4px;">'
        'Bot başlatıldığında trade verileri burada görünecek.</p></div>',
        unsafe_allow_html=True,
    )

    opt = load_optimization_results()
    if opt:
        st.markdown("---")
        st.markdown("### Active Parameters")
        param_table(opt.get("best_params", {}))


def _render_stats(df):
    """Render top-level stats."""
    total_pnl = df["pnl"].sum() if "pnl" in df.columns else 0
    total_trades = len(df)
    wins = (df["pnl"] > 0).sum() if "pnl" in df.columns else 0
    wr = wins / total_trades * 100 if total_trades > 0 else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total P&L", f"${total_pnl:.2f}", delta=f"${total_pnl:+.2f}")
    c2.metric("Trades", total_trades)
    c3.metric("Wins", wins)
    c4.metric("Win Rate", f"{wr:.1f}%")


def _render_equity(df):
    """Render live equity curve if capital_after exists."""
    if "capital_after" not in df.columns:
        return

    st.markdown("### Equity")
    fig = go.Figure(go.Scatter(
        x=df["exit_time"], y=df["capital_after"],
        mode="lines+markers",
        line=dict(color=EMERALD, width=2),
        marker=dict(size=5, color=EMERALD),
        hovertemplate="<b>$%{y:,.2f}</b><br>%{x}<extra></extra>",
    ))
    fig.update_layout(height=300, **CHART_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)


def _render_recent_trades(df):
    """Render recent trades table."""
    st.markdown("### Recent Trades")
    show_cols = [
        c for c in ["entry_time", "exit_time", "side", "entry_price",
                     "exit_price", "pnl", "pnl_pct", "reason"]
        if c in df.columns
    ]
    st.dataframe(
        df[show_cols].tail(25).sort_index(ascending=False),
        use_container_width=True, hide_index=True,
    )
