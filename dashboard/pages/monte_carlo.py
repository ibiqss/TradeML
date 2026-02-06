"""
Monte Carlo & Stress Testing Page for TradeBOTU Dashboard

Displays:
- Monte Carlo simulation results
- Confidence intervals
- Stress test scenarios
- VaR/CVaR metrics
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys
from pathlib import Path
from datetime import datetime
import sqlite3

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    from analysis.monte_carlo import MonteCarloSimulator
except ImportError:
    MonteCarloSimulator = None

st.set_page_config(
    page_title="Monte Carlo - TradeBOTU",
    page_icon="🎲",
    layout="wide"
)


def load_trade_pnls():
    """Load trade PnLs from database."""
    db_path = Path(__file__).parent.parent.parent / "data" / "trades.db"
    
    if db_path.exists():
        try:
            conn = sqlite3.connect(str(db_path))
            df = pd.read_sql_query("""
                SELECT pnl FROM trades 
                WHERE status = 'closed' AND pnl IS NOT NULL
                ORDER BY exit_time
            """, conn)
            conn.close()
            return df['pnl'].tolist()
        except:
            pass
    return []


def generate_sample_trades(n=100):
    """Generate sample trades for demonstration."""
    np.random.seed(42)
    trades = []
    for _ in range(n):
        if np.random.random() < 0.55:  # 55% win rate
            pnl = np.random.uniform(50, 300)
        else:
            pnl = -np.random.uniform(30, 150)
        trades.append(pnl)
    return trades


def render_equity_distribution(results):
    """Render histogram of final equity outcomes."""
    equities = [r.final_equity for r in results]
    
    fig = go.Figure()
    
    fig.add_trace(go.Histogram(
        x=equities,
        nbinsx=50,
        name='Distribution',
        marker_color='#00ff88',
        opacity=0.7
    ))
    
    # Add percentile lines
    p5 = np.percentile(equities, 5)
    p50 = np.percentile(equities, 50)
    p95 = np.percentile(equities, 95)
    
    fig.add_vline(x=p5, line_dash="dash", line_color="red", 
                  annotation_text=f"5%: ${p5:,.0f}")
    fig.add_vline(x=p50, line_dash="dash", line_color="yellow",
                  annotation_text=f"Median: ${p50:,.0f}")
    fig.add_vline(x=p95, line_dash="dash", line_color="green",
                  annotation_text=f"95%: ${p95:,.0f}")
    
    fig.update_layout(
        template='plotly_dark',
        height=400,
        xaxis_title="Final Equity ($)",
        yaxis_title="Frequency",
        title="Final Equity Distribution"
    )
    
    return fig


def render_drawdown_distribution(results):
    """Render histogram of max drawdown outcomes."""
    drawdowns = [r.max_drawdown_pct for r in results]
    
    fig = go.Figure()
    
    fig.add_trace(go.Histogram(
        x=drawdowns,
        nbinsx=30,
        name='Drawdown',
        marker_color='#ff4444',
        opacity=0.7
    ))
    
    fig.update_layout(
        template='plotly_dark',
        height=300,
        xaxis_title="Max Drawdown (%)",
        yaxis_title="Frequency",
        title="Max Drawdown Distribution"
    )
    
    return fig


def render_sample_paths(trade_pnls, n_paths=20, initial=10000):
    """Render sample equity paths."""
    np.random.seed(42)
    
    fig = go.Figure()
    
    for i in range(n_paths):
        shuffled = np.random.permutation(trade_pnls)
        equity = [initial]
        for pnl in shuffled:
            equity.append(equity[-1] + pnl)
        
        color = '#00ff8855' if equity[-1] > initial else '#ff444455'
        
        fig.add_trace(go.Scatter(
            x=list(range(len(equity))),
            y=equity,
            mode='lines',
            line=dict(color=color, width=1),
            showlegend=False,
            hoverinfo='skip'
        ))
    
    fig.update_layout(
        template='plotly_dark',
        height=400,
        xaxis_title="Trade #",
        yaxis_title="Equity ($)",
        title=f"Sample Equity Paths ({n_paths} simulations)"
    )
    
    return fig


def main():
    st.title("🎲 Monte Carlo Simulation")
    st.markdown("Statistical analysis of strategy robustness")
    
    st.divider()
    
    # Load or generate trades
    trade_pnls = load_trade_pnls()
    
    if len(trade_pnls) < 20:
        st.warning("Not enough trades in database. Using sample data for demonstration.")
        trade_pnls = generate_sample_trades(100)
        using_sample = True
    else:
        using_sample = False
    
    # Sidebar controls
    with st.sidebar:
        st.header("⚙️ Simulation Settings")
        
        n_runs = st.slider("Number of Runs", 100, 5000, 1000, 100)
        initial_equity = st.number_input("Initial Equity", 1000, 100000, 10000, 1000)
        ruin_threshold = st.slider("Ruin Threshold (%)", 10, 90, 50)
        
        run_simulation = st.button("🚀 Run Simulation", type="primary")
    
    # Run simulation
    if run_simulation or 'mc_results' not in st.session_state:
        if MonteCarloSimulator:
            mc = MonteCarloSimulator(
                trade_pnls=trade_pnls,
                initial_equity=initial_equity,
                ruin_threshold_pct=ruin_threshold/100
            )
            results = mc.run_simulation(n_runs=n_runs)
            summary = mc.summary
            
            st.session_state['mc_results'] = results
            st.session_state['mc_summary'] = summary
            st.session_state['mc'] = mc
        else:
            st.error("Monte Carlo module not found!")
            return
    else:
        results = st.session_state.get('mc_results', [])
        summary = st.session_state.get('mc_summary', None)
        mc = st.session_state.get('mc', None)
    
    if not results:
        st.info("Click 'Run Simulation' to start analysis.")
        return
    
    # Summary metrics
    st.subheader("📊 Simulation Summary")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Median Final", f"${summary.median_final_equity:,.0f}")
    with col2:
        st.metric("95% CI Lower", f"${summary.ci_95_lower:,.0f}")
    with col3:
        st.metric("95% CI Upper", f"${summary.ci_95_upper:,.0f}")
    with col4:
        st.metric("Worst Case", f"${summary.worst_case_equity:,.0f}")
    with col5:
        st.metric("Ruin Probability", f"{summary.probability_of_ruin:.1f}%",
                  delta="High Risk" if summary.probability_of_ruin > 5 else "Low Risk",
                  delta_color="inverse")
    
    st.divider()
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.plotly_chart(render_equity_distribution(results), use_container_width=True)
    
    with col2:
        st.plotly_chart(render_sample_paths(trade_pnls, n_paths=30, initial=initial_equity), 
                        use_container_width=True)
    
    st.divider()
    
    # Risk metrics
    st.subheader("⚠️ Risk Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Median Max DD", f"{summary.median_max_dd:.1f}%")
    with col2:
        st.metric("Worst Case DD", f"{summary.worst_case_dd:.1f}%")
    with col3:
        var = mc.get_var(0.95) if mc else 0
        st.metric("95% VaR", f"{var:.1f}%")
    with col4:
        cvar = mc.get_cvar(0.95) if mc else 0
        st.metric("95% CVaR", f"{cvar:.1f}%")
    
    # Drawdown chart
    st.plotly_chart(render_drawdown_distribution(results), use_container_width=True)
    
    st.divider()
    
    # Stress tests
    st.subheader("🔥 Stress Test Results")
    
    if mc:
        stress = mc.run_stress_test(losing_streak_length=10, adverse_conditions_factor=1.5)
        
        cols = st.columns(len(stress))
        
        for i, (scenario, result) in enumerate(stress.items()):
            with cols[i]:
                survived = result.get('survived', False)
                icon = "✅" if survived else "❌"
                
                st.markdown(f"### {icon} {scenario.replace('_', ' ').title()}")
                st.write(result.get('scenario', ''))
                st.metric("Final Equity", f"${result.get('final_equity', 0):,.0f}")
                st.metric("Max Drawdown", f"{result.get('max_drawdown_pct', 0):.1f}%")
    
    # Data info
    with st.expander("ℹ️ Data Information"):
        st.write(f"**Trades Used:** {len(trade_pnls)}")
        st.write(f"**Data Source:** {'Sample Data' if using_sample else 'Trade Database'}")
        st.write(f"**Simulation Runs:** {n_runs}")
        st.write(f"**Initial Equity:** ${initial_equity:,}")


if __name__ == "__main__":
    main()
