# -*- coding: utf-8 -*-
"""
Premium CSS injection — /prime-ui workflow.
Dark/moody aesthetic · Outfit + DM Sans · Emerald accent · Glassmorphism.
"""
import streamlit as st

PREMIUM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,700&family=Outfit:wght@600;700;800&display=swap');

    /* ── Base ── */
    :root {
        --bg-primary: #09090b; --bg-secondary: #18181b; --bg-elevated: #1c1c20;
        --bg-glass: rgba(24, 24, 27, 0.65);
        --text-primary: #fafafa; --text-secondary: #a1a1aa; --text-muted: #71717a;
        --accent: #10b981; --accent-dim: #059669;
        --accent-glow: rgba(16, 185, 129, 0.12);
        --danger: #f87171; --success: #34d399; --warning: #fbbf24;
        --border: #27272a; --border-subtle: #1f1f23;
    }

    .stApp {
        background: var(--bg-primary);
        background-image:
            radial-gradient(ellipse 80% 50% at 20% 20%, rgba(16,185,129,0.04), transparent),
            radial-gradient(ellipse 60% 40% at 80% 80%, rgba(99,102,241,0.03), transparent);
    }

    /* ── Typography ── */
    .stApp, .stApp p, .stApp span, .stApp div, .stMarkdown {
        font-family: 'DM Sans', -apple-system, sans-serif !important;
        color: var(--text-secondary) !important;
    }
    h1 {
        font-family: 'Outfit', sans-serif !important;
        color: var(--text-primary) !important;
        font-weight: 800 !important; letter-spacing: -0.03em !important;
        font-size: 2.2rem !important; line-height: 1.1 !important;
    }
    h2, h3 {
        font-family: 'Outfit', sans-serif !important;
        color: var(--text-primary) !important;
        font-weight: 700 !important; letter-spacing: -0.02em !important;
    }
    h3 { font-size: 1.15rem !important; color: var(--text-secondary) !important; }

    /* ── Metric Cards — Glassmorphism ── */
    div[data-testid="stMetric"] {
        background: var(--bg-glass);
        backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
        border: 1px solid var(--border); border-radius: 16px;
        padding: 20px 24px;
        transition: border-color 0.2s ease, transform 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: var(--accent); transform: translateY(-2px);
    }
    div[data-testid="stMetric"] label {
        color: var(--text-muted) !important; font-size: 0.78rem !important;
        text-transform: uppercase !important; letter-spacing: 0.06em !important;
        font-weight: 500 !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: var(--text-primary) !important;
        font-family: 'Outfit', sans-serif !important;
        font-size: 1.9rem !important; font-weight: 700 !important;
        letter-spacing: -0.02em !important;
    }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: var(--bg-secondary) !important;
        border-right: 1px solid var(--border) !important;
    }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--border); }
    .stTabs [data-baseweb="tab"] {
        background: transparent; border-radius: 8px 8px 0 0;
        padding: 10px 20px; color: var(--text-muted); font-weight: 500; border: none;
    }
    .stTabs [aria-selected="true"] {
        color: var(--accent) !important;
        border-bottom: 2px solid var(--accent) !important;
    }

    /* ── DataFrames ── */
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border); border-radius: 12px; overflow: hidden;
    }

    /* ── Expander ── */
    .streamlit-expanderHeader {
        color: var(--text-secondary) !important;
        border: 1px solid var(--border) !important;
        border-radius: 12px !important;
        background: var(--bg-glass) !important;
    }

    hr { border-color: var(--border) !important; opacity: 0.5; }

    /* ── Custom Elements ── */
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

    .brand-title {
        font-family: 'Outfit', sans-serif; font-weight: 800; font-size: 1.5rem;
        letter-spacing: -0.03em;
        background: linear-gradient(135deg, #10b981 0%, #6ee7b7 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .brand-sub {
        color: var(--text-muted); font-size: 0.72rem;
        text-transform: uppercase; letter-spacing: 0.1em; font-weight: 500;
    }

    /* ── Heatmap cell ── */
    .heatmap-cell {
        text-align: center; padding: 8px 4px; border-radius: 6px;
        font-size: 0.72rem; transition: transform 0.15s ease;
    }
    .heatmap-cell:hover { transform: scale(1.08); }

    /* ── Insight row ── */
    .insight-row {
        padding: 10px 14px; border-left: 3px solid var(--accent);
        background: rgba(16,185,129,0.04); border-radius: 0 8px 8px 0;
        margin-bottom: 8px; font-size: 0.85rem; color: var(--text-secondary);
    }
    .insight-row b { color: var(--text-primary); }

    /* ── Param row ── */
    .param-row {
        display: flex; justify-content: space-between; padding: 4px 0;
        border-bottom: 1px solid rgba(255,255,255,0.04); font-size: 0.82rem;
    }
    .param-key { color: var(--text-muted); }
    .param-val { color: var(--text-primary); font-weight: 500; }
</style>
"""


def inject_styles():
    """Inject premium CSS into the Streamlit app."""
    st.markdown(PREMIUM_CSS, unsafe_allow_html=True)
