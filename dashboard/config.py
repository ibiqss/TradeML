# -*- coding: utf-8 -*-
"""
Dashboard configuration — paths, colors, chart template.
"""

from pathlib import Path

# =============================================================================
# PATHS
# =============================================================================
BASE_DIR = Path(__file__).parent.parent
RESULTS_PATH = BASE_DIR / "analysis" / "optimization_results.json"
TRADES_CSV = BASE_DIR / "analysis" / "all_trades_GENETIC_V2 .csv"
LIVE_HISTORY = BASE_DIR / "logs" / "runtime" / "trade_history.json"
LIVE_HISTORY_LEGACY = BASE_DIR / "live_trading" / "trade_history.json"

# =============================================================================
# COLOR PALETTE — Emerald dominant + rose danger + indigo accent
# =============================================================================
EMERALD = "#10b981"
EMERALD_DIM = "#059669"
EMERALD_GLOW = "rgba(16, 185, 129, 0.12)"
ROSE = "#f87171"
ROSE_DIM = "#ef4444"
INDIGO = "#818cf8"
AMBER = "#fbbf24"
ZINC_50 = "#fafafa"
ZINC_400 = "#a1a1aa"
ZINC_500 = "#71717a"
ZINC_700 = "#3f3f46"
ZINC_800 = "#27272a"
ZINC_900 = "#18181b"
ZINC_950 = "#09090b"

CHART_PALETTE = [
    EMERALD,
    INDIGO,
    AMBER,
    ROSE,
    "#a78bfa",
    "#38bdf8",
    "#fb923c",
    "#34d399",
]

# =============================================================================
# PLOTLY CHART TEMPLATE
# =============================================================================
CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans, sans-serif", color=ZINC_400, size=12),
    xaxis=dict(gridcolor="rgba(255,255,255,0.04)", zeroline=False),
    yaxis=dict(gridcolor="rgba(255,255,255,0.04)", zeroline=False),
    margin=dict(l=0, r=0, t=10, b=0),
    hoverlabel=dict(bgcolor=ZINC_800, font_color=ZINC_50, bordercolor=ZINC_800),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=ZINC_400)),
)
