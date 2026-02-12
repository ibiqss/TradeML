# -*- coding: utf-8 -*-
"""
TradeBOTU Dashboard — Premium trading analytics.
Run: streamlit run dashboard.py
"""
import json
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# =============================================================================
# CONFIG
# =============================================================================
BASE_DIR = Path(__file__).parent
RESULTS_PATH = BASE_DIR / "analysis" / "optimization_results.json"
TRADES_CSV = BASE_DIR / "analysis" / "all_trades_GENETIC_V2 .csv"
LIVE_HISTORY = BASE_DIR / "live_trading" / "trade_history.json"

# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="TradeBOTU — Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# PREMIUM CSS — Dark/Moody + Industrial aesthetic
# Fonts: Outfit (headings) + DM Sans (body)
# Palette: Zinc-900 bg + Emerald-500 accent + Rose-500 danger
# =============================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,700&family=Outfit:wght@600;700;800&display=swap');

    /* ── Base ── */
    :root {
        --bg-primary: #09090b;
        --bg-secondary: #18181b;
        --bg-elevated: #1c1c20;
        --bg-glass: rgba(24, 24, 27, 0.65);
        --text-primary: #fafafa;
        --text-secondary: #a1a1aa;
        --text-muted: #71717a;
        --accent: #10b981;
        --accent-dim: #059669;
        --accent-glow: rgba(16, 185, 129, 0.12);
        --danger: #f87171;
        --success: #34d399;
        --warning: #fbbf24;
        --border: #27272a;
        --border-subtle: #1f1f23;
    }

    .stApp {
        background: var(--bg-primary);
        background-image:
            radial-gradient(ellipse 80% 50% at 20% 20%, rgba(16, 185, 129, 0.04), transparent),
            radial-gradient(ellipse 60% 40% at 80% 80%, rgba(99, 102, 241, 0.03), transparent);
    }

    /* ── Typography ── */
    .stApp, .stApp p, .stApp span, .stApp div, .stMarkdown {
        font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: var(--text-secondary) !important;
    }
    h1 {
        font-family: 'Outfit', sans-serif !important;
        color: var(--text-primary) !important;
        font-weight: 800 !important;
        letter-spacing: -0.03em !important;
        font-size: 2.2rem !important;
        line-height: 1.1 !important;
    }
    h2, h3 {
        font-family: 'Outfit', sans-serif !important;
        color: var(--text-primary) !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em !important;
    }
    h3 { font-size: 1.15rem !important; color: var(--text-secondary) !important; }

    /* ── Metric Cards — Glassmorphism ── */
    div[data-testid="stMetric"] {
        background: var(--bg-glass);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 20px 24px;
        transition: border-color 0.2s ease, transform 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: var(--accent);
        transform: translateY(-2px);
    }
    div[data-testid="stMetric"] label {
        color: var(--text-muted) !important;
        font-size: 0.78rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.06em !important;
        font-weight: 500 !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: var(--text-primary) !important;
        font-family: 'Outfit', sans-serif !important;
        font-size: 1.9rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
        font-size: 0.8rem !important;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: var(--bg-secondary) !important;
        border-right: 1px solid var(--border) !important;
    }
    section[data-testid="stSidebar"] .stRadio label {
        color: var(--text-secondary) !important;
        font-weight: 500 !important;
    }
    section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:hover {
        color: var(--accent) !important;
    }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        border-bottom: 1px solid var(--border);
        padding-bottom: 0;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        color: var(--text-muted);
        font-weight: 500;
        border: none;
        transition: color 0.2s ease;
    }
    .stTabs [data-baseweb="tab"]:hover { color: var(--text-secondary); }
    .stTabs [aria-selected="true"] {
        color: var(--accent) !important;
        border-bottom: 2px solid var(--accent) !important;
        background: transparent !important;
    }

    /* ── DataFrames ── */
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 12px;
        overflow: hidden;
    }

    /* ── Expander ── */
    .streamlit-expanderHeader {
        color: var(--text-secondary) !important;
        border: 1px solid var(--border) !important;
        border-radius: 12px !important;
        background: var(--bg-glass) !important;
    }

    /* ── Multiselect / Select ── */
    .stMultiSelect, .stSelectbox { color: var(--text-primary) !important; }

    /* ── Horizontal rule ── */
    hr { border-color: var(--border) !important; opacity: 0.5; }

    /* ── Custom badge ── */
    .badge-live {
        display: inline-flex; align-items: center; gap: 6px;
        background: rgba(239,68,68,0.15); color: #f87171;
        padding: 4px 12px; border-radius: 100px; font-size: 0.75rem;
        font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase;
    }
    .badge-live::before {
        content: ''; width: 6px; height: 6px; border-radius: 50%;
        background: #ef4444; animation: pulse-dot 1.5s infinite;
    }
    @keyframes pulse-dot {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.5; transform: scale(1.3); }
    }

    /* ── Logo/Brand ── */
    .brand-title {
        font-family: 'Outfit', sans-serif;
        font-weight: 800; font-size: 1.5rem;
        letter-spacing: -0.03em;
        background: linear-gradient(135deg, var(--accent) 0%, #6ee7b7 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .brand-sub {
        color: var(--text-muted); font-size: 0.72rem;
        text-transform: uppercase; letter-spacing: 0.1em; font-weight: 500;
    }

    /* ── Stat highlight ── */
    .stat-accent [data-testid="stMetricValue"] {
        color: var(--accent) !important;
    }
    .stat-danger [data-testid="stMetricValue"] {
        color: var(--danger) !important;
    }
</style>
""", unsafe_allow_html=True)

# Plotly theme
CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans, sans-serif", color="#a1a1aa", size=12),
    xaxis=dict(gridcolor="rgba(255,255,255,0.04)", zeroline=False),
    yaxis=dict(gridcolor="rgba(255,255,255,0.04)", zeroline=False),
    margin=dict(l=0, r=0, t=10, b=0),
    hoverlabel=dict(bgcolor="#27272a", font_color="#fafafa", bordercolor="#27272a"),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#a1a1aa")),
)

EMERALD = "#10b981"
EMERALD_DIM = "#059669"
ROSE = "#f87171"
INDIGO = "#818cf8"
AMBER = "#fbbf24"


# =============================================================================
# DATA LOADING
# =============================================================================
@st.cache_data(ttl=30)
def load_optimization_results() -> dict | None:
    if not RESULTS_PATH.exists():
        return None
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


@st.cache_data(ttl=30)
def load_backtest_trades() -> pd.DataFrame:
    if not TRADES_CSV.exists():
        return pd.DataFrame()
    df = pd.read_csv(TRADES_CSV)
    df["entry_time"] = pd.to_datetime(df["entry_time"])
    df["exit_time"] = pd.to_datetime(df["exit_time"])
    df["pnl"] = pd.to_numeric(df["pnl"], errors="coerce")
    df["pnl_pct_num"] = df["pnl_pct"].astype(str).str.rstrip("%").astype(float)
    df["duration_min"] = (df["exit_time"] - df["entry_time"]).dt.total_seconds() / 60
    df["date"] = df["exit_time"].dt.date
    return df


@st.cache_data(ttl=10)
def load_live_trades() -> pd.DataFrame:
    if not LIVE_HISTORY.exists():
        return pd.DataFrame()
    try:
        data = json.loads(LIVE_HISTORY.read_text(encoding="utf-8"))
        trades = data if isinstance(data, list) else data.get("trades", [])
        if not trades:
            return pd.DataFrame()
        df = pd.DataFrame(trades)
        for col in ("entry_time", "exit_time"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col])
        return df
    except Exception:
        return pd.DataFrame()


# =============================================================================
# SIDEBAR — Brand + Navigation
# =============================================================================
with st.sidebar:
    st.markdown('<p class="brand-title">TradeBOTU</p>', unsafe_allow_html=True)
    st.markdown('<p class="brand-sub">Quantitative Trading Analytics</p>', unsafe_allow_html=True)
    st.markdown("---")

    opt = load_optimization_results()
    if opt:
        ts = opt.get("timestamp", "")[:16].replace("T", " · ")
        st.caption(f"📡 Last optimization: {ts}")

    st.markdown("")
    page = st.radio(
        "NAV",
        ["📈 Backtest", "🔴 Live", "🔬 Deep Analysis"],
        label_visibility="collapsed",
    )
    
    st.markdown("---")
    st.caption(f"v5.0 · {datetime.now().strftime('%H:%M')}")


# =============================================================================
# PAGE 1: BACKTEST
# =============================================================================
def page_backtest():
    opt = load_optimization_results()
    df = load_backtest_trades()

    if opt is None:
        st.warning("optimization_results.json bulunamadı")
        return

    m = opt.get("metrics", {})
    params = opt.get("best_params", {})

    # ── Hero metrics — asymmetric: 1 big + 5 small ──
    col_hero, col_gap, col_stats = st.columns([1.8, 0.1, 3])

    with col_hero:
        st.markdown("# Backtest<br>Results", unsafe_allow_html=True)
        pnl_val = m.get("total_pnl_pct", 0)
        st.markdown(
            f'<div style="margin-top:12px;">'
            f'<span style="font-family:Outfit;font-size:3.2rem;font-weight:800;'
            f'letter-spacing:-0.03em;color:#10b981;">+{pnl_val:,.0f}%</span>'
            f'<br><span style="color:#71717a;font-size:0.82rem;text-transform:uppercase;'
            f'letter-spacing:0.08em;">Total Return</span></div>',
            unsafe_allow_html=True,
        )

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

    # ── Equity Curve — Full width, dramatic ──
    st.markdown("### Equity Curve")
    fig_eq = go.Figure()
    fig_eq.add_trace(go.Scatter(
        x=df["exit_time"], y=df["capital_after"],
        mode="lines",
        line=dict(color=EMERALD, width=1.8),
        fill="tozeroy",
        fillcolor="rgba(16, 185, 129, 0.06)",
        hovertemplate="<b>$%{y:,.0f}</b><br>%{x}<extra></extra>",
    ))
    fig_eq.update_layout(height=340, **CHART_LAYOUT, yaxis_title="Capital ($)")
    st.plotly_chart(fig_eq, use_container_width=True)

    # ── Middle row: Daily PnL + Exit Reasons ── (2:1 asymmetric)
    col_daily, col_exits = st.columns([2.5, 1])

    with col_daily:
        st.markdown("### Daily P&L")
        daily_pnl = df.groupby("date")["pnl"].sum().reset_index()
        colors = [EMERALD if v >= 0 else ROSE for v in daily_pnl["pnl"]]
        fig_daily = go.Figure(go.Bar(
            x=daily_pnl["date"], y=daily_pnl["pnl"],
            marker_color=colors,
            hovertemplate="<b>$%{y:,.0f}</b><br>%{x}<extra></extra>",
        ))
        fig_daily.update_layout(height=280, **CHART_LAYOUT, yaxis_title="PnL ($)")
        st.plotly_chart(fig_daily, use_container_width=True)

    with col_exits:
        st.markdown("### Exit Reasons")
        reason_counts = df["reason"].value_counts()
        palette = [EMERALD, INDIGO, AMBER, ROSE, "#a78bfa", "#38bdf8", "#fb923c"]
        fig_exit = go.Figure(go.Pie(
            labels=reason_counts.index, values=reason_counts.values,
            hole=0.55,
            marker=dict(colors=palette[:len(reason_counts)]),
            textinfo="label+percent",
            textfont=dict(size=11, color="#a1a1aa"),
            hovertemplate="<b>%{label}</b><br>%{value} trades (%{percent})<extra></extra>",
        ))
        fig_exit.update_layout(
            height=280, showlegend=False,
            **{k: v for k, v in CHART_LAYOUT.items() if k not in ("xaxis", "yaxis")},
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_exit, use_container_width=True)

    # ── Bottom: Side split + Params ──
    col_side, col_params = st.columns([1, 2])

    with col_side:
        st.markdown("### LONG vs SHORT")
        side_data = df.groupby("side").agg(
            trades=("pnl", "count"),
            total_pnl=("pnl", "sum"),
            win_rate=("pnl", lambda x: (x > 0).mean() * 100),
        ).reset_index()
        side_data.columns = ["Side", "Trades", "Total PnL ($)", "Win Rate %"]
        side_data["Total PnL ($)"] = side_data["Total PnL ($)"].map(lambda x: f"${x:,.0f}")
        side_data["Win Rate %"] = side_data["Win Rate %"].map(lambda x: f"{x:.1f}%")
        st.dataframe(side_data, use_container_width=True, hide_index=True)

    with col_params:
        st.markdown("### Optimized Parameters")
        # 3 columns of params
        param_items = list(params.items())
        n = len(param_items)
        third = n // 3 + 1
        p1, p2, p3 = st.columns(3)
        for col_p, chunk in [(p1, param_items[:third]), (p2, param_items[third:2*third]), (p3, param_items[2*third:])]:
            with col_p:
                for k, v in chunk:
                    formatted = f"{v:.4f}" if isinstance(v, float) else str(v)
                    st.markdown(
                        f'<div style="display:flex;justify-content:space-between;padding:3px 0;'
                        f'border-bottom:1px solid rgba(255,255,255,0.04);font-size:0.82rem;">'
                        f'<span style="color:#71717a;">{k}</span>'
                        f'<span style="color:#fafafa;font-weight:500;">{formatted}</span></div>',
                        unsafe_allow_html=True,
                    )


# =============================================================================
# PAGE 2: LIVE
# =============================================================================
def page_live():
    st.markdown("# Live Trading")
    st.markdown('<span class="badge-live">LIVE</span>', unsafe_allow_html=True)
    st.markdown("")

    df = load_live_trades()

    if df.empty:
        st.markdown(
            '<div style="text-align:center;padding:80px 0;">'
            '<p style="font-size:3rem;margin:0;">⏳</p>'
            '<p style="color:#71717a;font-size:1rem;margin-top:12px;">'
            'Bot henüz çalışmıyor veya trade geçmişi yok.</p>'
            '<p style="color:#52525b;font-size:0.82rem;margin-top:4px;">'
            'Bot başlatıldığında trade verileri burada görünecek.</p></div>',
            unsafe_allow_html=True,
        )

        # Show active optimization params
        opt = load_optimization_results()
        if opt:
            st.markdown("---")
            st.markdown("### Active Parameters")
            params = opt.get("best_params", {})
            cols = st.columns(5)
            for i, (k, v) in enumerate(params.items()):
                with cols[i % 5]:
                    formatted = f"{v:.4f}" if isinstance(v, float) else str(v)
                    st.metric(k.replace("_", " ").title(), formatted)
        return

    # Stats
    total_pnl = df["pnl"].sum() if "pnl" in df.columns else 0
    total_trades = len(df)
    wins = (df["pnl"] > 0).sum() if "pnl" in df.columns else 0
    wr = wins / total_trades * 100 if total_trades > 0 else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total P&L", f"${total_pnl:.2f}", delta=f"${total_pnl:+.2f}")
    c2.metric("Trades", total_trades)
    c3.metric("Wins", wins)
    c4.metric("Win Rate", f"{wr:.1f}%")

    st.markdown("---")

    if "capital_after" in df.columns:
        st.markdown("### Equity")
        fig = go.Figure(go.Scatter(
            x=df["exit_time"], y=df["capital_after"],
            mode="lines+markers",
            line=dict(color=EMERALD, width=2),
            marker=dict(size=5, color=EMERALD),
        ))
        fig.update_layout(height=300, **CHART_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Recent Trades")
    show_cols = [c for c in ["entry_time", "exit_time", "side", "entry_price", "exit_price", "pnl", "pnl_pct", "reason"] if c in df.columns]
    st.dataframe(df[show_cols].tail(25).sort_index(ascending=False), use_container_width=True, hide_index=True)


# =============================================================================
# PAGE 3: DEEP ANALYSIS
# =============================================================================
def page_analysis():
    st.markdown("# Deep Analysis")

    df = load_backtest_trades()
    if df.empty:
        st.warning("Trade verisi bulunamadı")
        return

    # ── Filters — compact row ──
    f1, f2, f3 = st.columns([1, 1, 2])
    with f1:
        side_filter = st.multiselect("Side", df["side"].unique().tolist(), default=df["side"].unique().tolist())
    with f2:
        reason_filter = st.multiselect("Exit", df["reason"].unique().tolist(), default=df["reason"].unique().tolist())
    with f3:
        date_range = st.date_input("Period", value=(df["entry_time"].min().date(), df["entry_time"].max().date()))

    mask = df["side"].isin(side_filter) & df["reason"].isin(reason_filter)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        mask = mask & (df["entry_time"].dt.date >= date_range[0]) & (df["entry_time"].dt.date <= date_range[1])
    filtered = df[mask].copy()

    # Stats row
    c1, c2, c3, c4, c5 = st.columns(5)
    total = filtered["pnl"].sum()
    wins = (filtered["pnl"] > 0).sum()
    wr = wins / len(filtered) * 100 if len(filtered) > 0 else 0
    avg_pnl = filtered["pnl_pct_num"].mean() if len(filtered) > 0 else 0
    avg_dur = filtered["duration_min"].mean() if len(filtered) > 0 else 0

    c1.metric("PnL", f"${total:,.0f}")
    c2.metric("Win Rate", f"{wr:.1f}%")
    c3.metric("Avg Return", f"{avg_pnl:.2f}%")
    c4.metric("Avg Duration", f"{avg_dur:.0f}m")
    c5.metric("Trades", f"{len(filtered):,}")

    st.markdown("")

    # ── Charts: PnL scatter + Drawdown (asymmetric) ──
    col_l, col_r = st.columns([1.6, 1])

    with col_l:
        st.markdown("### Return Distribution")
        fig_sc = px.scatter(
            filtered, x="entry_time", y="pnl_pct_num", color="side",
            size=filtered["pnl"].abs().clip(lower=0.5),
            color_discrete_map={"LONG": EMERALD, "SHORT": INDIGO},
            opacity=0.55,
        )
        fig_sc.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.15)")
        fig_sc.update_layout(height=320, **CHART_LAYOUT, yaxis_title="Return %")
        st.plotly_chart(fig_sc, use_container_width=True)

    with col_r:
        st.markdown("### Drawdown")
        equity = filtered["capital_after"].values
        if len(equity) > 0:
            running_max = pd.Series(equity).expanding().max()
            dd = (pd.Series(equity) - running_max) / running_max * 100
            fig_dd = go.Figure(go.Scatter(
                x=filtered["exit_time"], y=dd,
                mode="lines", fill="tozeroy",
                line=dict(color=ROSE, width=1),
                fillcolor="rgba(248,113,113,0.08)",
            ))
            fig_dd.update_layout(height=320, **CHART_LAYOUT, yaxis_title="Drawdown %")
            st.plotly_chart(fig_dd, use_container_width=True)

    # ── Exit reason stats table ──
    st.markdown("### Performance by Exit Reason")
    reason_stats = filtered.groupby("reason").agg(
        count=("pnl", "count"),
        total_pnl=("pnl", "sum"),
        avg_return=("pnl_pct_num", "mean"),
        win_rate=("pnl", lambda x: (x > 0).mean() * 100),
    ).sort_values("total_pnl", ascending=False).reset_index()
    reason_stats.columns = ["Reason", "Count", "Total PnL ($)", "Avg Return %", "Win Rate %"]
    reason_stats["Total PnL ($)"] = reason_stats["Total PnL ($)"].map(lambda x: f"${x:,.0f}")
    reason_stats["Avg Return %"] = reason_stats["Avg Return %"].map(lambda x: f"{x:.2f}%")
    reason_stats["Win Rate %"] = reason_stats["Win Rate %"].map(lambda x: f"{x:.1f}%")
    st.dataframe(reason_stats, use_container_width=True, hide_index=True)

    # ── Best/Worst — side by side ──
    col_best, col_worst = st.columns(2)
    show = ["entry_time", "side", "pnl", "pnl_pct", "reason"]

    with col_best:
        st.markdown("### 🏆 Top 10 Trades")
        st.dataframe(filtered.nlargest(10, "pnl")[show], use_container_width=True, hide_index=True)

    with col_worst:
        st.markdown("### 💀 Bottom 10 Trades")
        st.dataframe(filtered.nsmallest(10, "pnl")[show], use_container_width=True, hide_index=True)

    # ── Full table ──
    with st.expander("📋 Full Trade Log", expanded=False):
        st.dataframe(
            filtered[["entry_time", "exit_time", "side", "entry_price", "exit_price", "pnl", "pnl_pct", "reason", "capital_after"]].sort_index(ascending=False),
            use_container_width=True, hide_index=True, height=500,
        )


# =============================================================================
# ROUTING
# =============================================================================
if "Backtest" in page:
    page_backtest()
elif "Live" in page:
    page_live()
elif "Analysis" in page:
    page_analysis()
