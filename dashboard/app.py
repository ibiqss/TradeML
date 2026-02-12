# -*- coding: utf-8 -*-
"""
TradeBOTU Dashboard — Entry point.
Run: streamlit run dashboard/app.py
"""
from datetime import datetime

import streamlit as st

from .components.styles import inject_styles
from .pages import backtest, live, analysis

# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="TradeBOTU — Analytics",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject premium CSS
inject_styles()

# =============================================================================
# SIDEBAR — Brand + Navigation
# =============================================================================
with st.sidebar:
    st.markdown('<p class="brand-title">TradeBOTU</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="brand-sub">Quantitative Trading Analytics</p>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    page = st.radio(
        "NAV",
        ["📈 Backtest", "🔴 Live", "🔬 Analysis"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.caption(f"v5.0 · {datetime.now().strftime('%H:%M')}")

# =============================================================================
# PAGE ROUTING
# =============================================================================
if "Backtest" in page:
    backtest.render()
elif "Live" in page:
    live.render()
elif "Analysis" in page:
    analysis.render()
