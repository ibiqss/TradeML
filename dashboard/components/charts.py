# -*- coding: utf-8 -*-
"""
Chart builder components — all Plotly-based.
Includes features ported from trade_visualizer.html:
  - Equity curve, daily PnL, exit reason donut
  - PnL scatter, drawdown
  - Hourly loss heatmap, streak analysis
"""
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from dashboard.config import (
    CHART_LAYOUT, CHART_PALETTE,
    EMERALD, EMERALD_GLOW, ROSE, INDIGO, AMBER,
    ZINC_400, ZINC_500, ZINC_800, ZINC_50,
)

# Streamlit 1.52+ uses width='stretch' instead of use_container_width
_CHART_KWARGS = dict(use_container_width=True)


def _chart_layout(**overrides):
    """Merge CHART_LAYOUT with overrides (overrides win)."""
    merged = {**CHART_LAYOUT, **overrides}
    return merged


def equity_curve(df: pd.DataFrame, height: int = 340) -> None:
    """Equity curve — filled area chart."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["exit_time"], y=df["capital_after"],
        mode="lines",
        line=dict(color=EMERALD, width=1.8),
        fill="tozeroy",
        fillcolor="rgba(16, 185, 129, 0.06)",
        hovertemplate="<b>$%{y:,.0f}</b><br>%{x}<extra></extra>",
    ))
    fig.update_layout(**_chart_layout(height=height, yaxis_title="Capital ($)"))
    st.plotly_chart(fig, **_CHART_KWARGS)


def daily_pnl_bars(df: pd.DataFrame, height: int = 280) -> None:
    """Daily P&L bar chart — green for profit, red for loss."""
    daily = df.groupby("date")["pnl"].sum().reset_index()
    colors = [EMERALD if v >= 0 else ROSE for v in daily["pnl"]]
    fig = go.Figure(go.Bar(
        x=daily["date"], y=daily["pnl"],
        marker_color=colors,
        hovertemplate="<b>$%{y:,.0f}</b><br>%{x}<extra></extra>",
    ))
    fig.update_layout(**_chart_layout(height=height, yaxis_title="PnL ($)"))
    st.plotly_chart(fig, **_CHART_KWARGS)


def exit_reason_donut(df: pd.DataFrame, height: int = 280) -> None:
    """Exit reason distribution — donut chart."""
    reason_counts = df["reason"].value_counts()
    fig = go.Figure(go.Pie(
        labels=reason_counts.index, values=reason_counts.values,
        hole=0.55,
        marker=dict(colors=CHART_PALETTE[:len(reason_counts)]),
        textinfo="label+percent",
        textfont=dict(size=11, color=ZINC_400),
        hovertemplate="<b>%{label}</b><br>%{value} trades (%{percent})<extra></extra>",
    ))
    # Pie chart needs no xaxis/yaxis, and custom margin
    pie_layout = {k: v for k, v in CHART_LAYOUT.items() if k not in ("xaxis", "yaxis", "margin")}
    fig.update_layout(
        height=height, showlegend=False,
        margin=dict(l=10, r=10, t=10, b=10),
        **pie_layout,
    )
    st.plotly_chart(fig, **_CHART_KWARGS)


def pnl_scatter(df: pd.DataFrame, height: int = 320) -> None:
    """PnL scatter plot — sized by absolute PnL, colored by side."""
    fig = px.scatter(
        df, x="entry_time", y="pnl_pct_num", color="side",
        size=df["pnl"].abs().clip(lower=0.5),
        color_discrete_map={"LONG": EMERALD, "SHORT": INDIGO},
        opacity=0.55,
    )
    fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.15)")
    fig.update_layout(**_chart_layout(height=height, yaxis_title="Return %"))
    st.plotly_chart(fig, **_CHART_KWARGS)


def drawdown_chart(df: pd.DataFrame, height: int = 320) -> None:
    """Drawdown chart — filled area below zero."""
    equity = df["capital_after"].values
    if len(equity) == 0:
        return
    running_max = pd.Series(equity).expanding().max()
    dd = (pd.Series(equity) - running_max) / running_max * 100

    fig = go.Figure(go.Scatter(
        x=df["exit_time"], y=dd,
        mode="lines", fill="tozeroy",
        line=dict(color=ROSE, width=1),
        fillcolor="rgba(248,113,113,0.08)",
        hovertemplate="<b>%{y:.2f}%</b><br>%{x}<extra></extra>",
    ))
    fig.update_layout(**_chart_layout(height=height, yaxis_title="Drawdown %"))
    st.plotly_chart(fig, **_CHART_KWARGS)


def hourly_heatmap(df: pd.DataFrame) -> None:
    """Hourly loss heatmap — ported from trade_visualizer.html."""
    losses = df[df["pnl"] < 0].copy()
    if losses.empty:
        st.info("No losses to analyze")
        return

    hour_data = []
    for h in range(24):
        h_losses = losses[losses["hour"] == h]
        hour_data.append({
            "hour": f"{h:02d}:00",
            "count": len(h_losses),
            "total_loss": h_losses["pnl"].sum() if len(h_losses) > 0 else 0,
        })

    max_count = max(d["count"] for d in hour_data) if hour_data else 1

    # Render as 2 rows of 12
    for row_start in (0, 12):
        cols = st.columns(12)
        for i, col in enumerate(cols):
            idx = row_start + i
            d = hour_data[idx]
            intensity = d["count"] / max_count if max_count > 0 else 0
            bg = f"rgba(248,81,73,{0.05 + intensity * 0.5})" if d["count"] > 0 else "rgba(255,255,255,0.02)"
            val = f"{d['count']}" if d["count"] > 0 else "–"
            loss_txt = f"${d['total_loss']:,.0f}" if d["count"] > 0 else ""

            with col:
                st.markdown(
                    f'<div class="heatmap-cell" style="background:{bg}">'
                    f'<div style="color:#71717a;font-size:0.65rem;">{d["hour"]}</div>'
                    f'<div style="color:#fafafa;font-weight:600;">{val}</div>'
                    f'<div style="color:#f87171;font-size:0.6rem;">{loss_txt}</div></div>',
                    unsafe_allow_html=True,
                )


def streak_analysis(df: pd.DataFrame) -> None:
    """Win/loss streak analysis — ported from trade_visualizer.html."""
    if df.empty:
        return

    streaks = []
    current_len = 0
    current_pnl = 0.0
    current_type = ""
    start_time = None

    for _, row in df.iterrows():
        is_win = row["pnl"] > 0
        row_type = "win" if is_win else "loss"

        if row_type == current_type:
            current_len += 1
            current_pnl += row["pnl"]
        else:
            if current_len >= 2:
                streaks.append({
                    "type": current_type,
                    "length": current_len,
                    "pnl": current_pnl,
                    "start": start_time,
                })
            current_type = row_type
            current_len = 1
            current_pnl = row["pnl"]
            start_time = row["entry_time"]

    # Final streak
    if current_len >= 2:
        streaks.append({
            "type": current_type,
            "length": current_len,
            "pnl": current_pnl,
            "start": start_time,
        })

    if not streaks:
        st.info("No streaks of 2+ found")
        return

    loss_streaks = sorted(
        [s for s in streaks if s["type"] == "loss"],
        key=lambda s: s["pnl"],
    )[:5]

    win_streaks = sorted(
        [s for s in streaks if s["type"] == "win"],
        key=lambda s: -s["length"],
    )[:5]

    col_w, col_l = st.columns(2)

    with col_w:
        st.markdown("**🏆 Best Win Streaks**")
        for s in win_streaks:
            st.markdown(
                f'<div class="insight-row" style="border-left-color:#10b981;">'
                f'<b>{s["length"]}x</b> wins → <b style="color:#10b981;">+${s["pnl"]:,.0f}</b>'
                f' <span style="color:#71717a;font-size:0.75rem;">({s["start"].strftime("%m/%d %H:%M")})</span></div>',
                unsafe_allow_html=True,
            )

    with col_l:
        st.markdown("**💀 Worst Loss Streaks**")
        for s in loss_streaks:
            st.markdown(
                f'<div class="insight-row" style="border-left-color:#f87171;background:rgba(248,113,113,0.04);">'
                f'<b>{s["length"]}x</b> losses → <b style="color:#f87171;">${s["pnl"]:,.0f}</b>'
                f' <span style="color:#71717a;font-size:0.75rem;">({s["start"].strftime("%m/%d %H:%M")})</span></div>',
                unsafe_allow_html=True,
            )


def side_stats_table(df: pd.DataFrame) -> None:
    """LONG vs SHORT performance comparison."""
    side_data = df.groupby("side").agg(
        trades=("pnl", "count"),
        total_pnl=("pnl", "sum"),
        win_rate=("pnl", lambda x: (x > 0).mean() * 100),
        avg_pnl=("pnl_pct_num", "mean"),
    ).reset_index()
    side_data.columns = ["Side", "Trades", "Total PnL", "Win Rate %", "Avg Return %"]
    side_data["Total PnL"] = side_data["Total PnL"].map(lambda x: f"${x:,.0f}")
    side_data["Win Rate %"] = side_data["Win Rate %"].map(lambda x: f"{x:.1f}%")
    side_data["Avg Return %"] = side_data["Avg Return %"].map(lambda x: f"{x:.2f}%")
    st.dataframe(side_data, **_CHART_KWARGS, hide_index=True)


def reason_stats_table(df: pd.DataFrame) -> None:
    """Performance breakdown by exit reason."""
    stats = df.groupby("reason").agg(
        count=("pnl", "count"),
        total_pnl=("pnl", "sum"),
        avg_return=("pnl_pct_num", "mean"),
        win_rate=("pnl", lambda x: (x > 0).mean() * 100),
    ).sort_values("total_pnl", ascending=False).reset_index()
    stats.columns = ["Reason", "Count", "Total PnL", "Avg Return %", "Win Rate %"]
    stats["Total PnL"] = stats["Total PnL"].map(lambda x: f"${x:,.0f}")
    stats["Avg Return %"] = stats["Avg Return %"].map(lambda x: f"{x:.2f}%")
    stats["Win Rate %"] = stats["Win Rate %"].map(lambda x: f"{x:.1f}%")
    st.dataframe(stats, **_CHART_KWARGS, hide_index=True)
