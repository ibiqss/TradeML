"""
Analytics Page for TradeBOTU Dashboard

Detailed trade performance analysis.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis.trade_analytics import TradeAnalytics

st.set_page_config(
    page_title="Trade Analytics - TradeBOTU",
    page_icon="📊",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f 0%, #0a1929 100%);
        padding: 20px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


def main():
    st.title("📊 Trade Analytics")
    st.markdown("Deep dive into your trading performance")
    
    # Initialize analytics
    analytics = TradeAnalytics()
    
    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🎯 Strategy Analysis",
        "⏰ Time Analysis", 
        "⚠️ Risk Metrics",
        "📋 Reports"
    ])
    
    # ==================== TAB 1: STRATEGY ====================
    with tab1:
        st.subheader("Performance by Strategy/Side")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### By Trade Side")
            strategy_df = analytics.strategy_performance()
            
            if not strategy_df.empty:
                fig = px.bar(
                    strategy_df,
                    x='strategy',
                    y='total_pnl',
                    color='win_rate',
                    color_continuous_scale=['red', 'yellow', 'green'],
                    title="PnL by Side"
                )
                fig.update_layout(template='plotly_dark', height=350)
                st.plotly_chart(fig, use_container_width=True)
                
                st.dataframe(strategy_df, use_container_width=True, hide_index=True)
            else:
                st.info("No closed trades yet.")
        
        with col2:
            st.markdown("### By Symbol")
            symbol_df = analytics.symbol_performance()
            
            if not symbol_df.empty:
                fig = px.pie(
                    symbol_df,
                    values='trades',
                    names='symbol',
                    title="Trade Distribution"
                )
                fig.update_layout(template='plotly_dark', height=350)
                st.plotly_chart(fig, use_container_width=True)
                
                st.dataframe(symbol_df, use_container_width=True, hide_index=True)
            else:
                st.info("No trade data.")
    
    # ==================== TAB 2: TIME ====================
    with tab2:
        st.subheader("Time-Based Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Hourly Performance")
            hourly_df = analytics.hourly_performance()
            
            if not hourly_df.empty:
                fig = go.Figure()
                
                fig.add_trace(go.Bar(
                    x=hourly_df['hour'],
                    y=hourly_df['total_pnl'],
                    name='Total PnL',
                    marker_color=['green' if x > 0 else 'red' for x in hourly_df['total_pnl']]
                ))
                
                fig.update_layout(
                    template='plotly_dark',
                    height=350,
                    xaxis_title="Hour (UTC)",
                    yaxis_title="PnL ($)"
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No hourly data available.")
        
        with col2:
            st.markdown("### Daily Performance")
            daily_df = analytics.daily_performance()
            
            if not daily_df.empty:
                fig = px.bar(
                    daily_df,
                    x='day_of_week',
                    y='total_pnl',
                    color='total_pnl',
                    color_continuous_scale=['red', 'yellow', 'green'],
                    title=""
                )
                fig.update_layout(template='plotly_dark', height=350)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No daily data available.")
        
        st.markdown("### Weekly Summary")
        weekly_df = analytics.weekly_summary()
        
        if not weekly_df.empty:
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=weekly_df['year_week'],
                y=weekly_df['cumulative_pnl'],
                mode='lines+markers',
                name='Cumulative PnL',
                line=dict(color='#00ff88', width=2),
                fill='tozeroy'
            ))
            
            fig.update_layout(
                template='plotly_dark',
                height=300,
                xaxis_title="Week",
                yaxis_title="Cumulative PnL ($)"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No weekly data available.")
    
    # ==================== TAB 3: RISK ====================
    with tab3:
        st.subheader("Risk Metrics")
        
        metrics = analytics.calculate_risk_metrics()
        drawdown = analytics.calculate_drawdown()
        
        if metrics:
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Profit Factor", f"{metrics.get('profit_factor', 0):.2f}")
                st.metric("Win Rate", f"{metrics.get('win_rate', 0):.1f}%")
            
            with col2:
                st.metric("Sharpe Ratio", f"{metrics.get('sharpe_ratio', 0):.2f}")
                st.metric("Expectancy", f"${metrics.get('expectancy', 0):.2f}")
            
            with col3:
                st.metric("Avg Win", f"${metrics.get('avg_win', 0):.2f}")
                st.metric("Best Trade", f"${metrics.get('best_trade', 0):.2f}")
            
            with col4:
                st.metric("Avg Loss", f"${metrics.get('avg_loss', 0):.2f}")
                st.metric("Worst Trade", f"${metrics.get('worst_trade', 0):.2f}")
            
            st.divider()
            
            # Drawdown info
            st.markdown("### Drawdown Analysis")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Max Drawdown", f"${drawdown.get('max_drawdown', 0):.2f}")
            with col2:
                st.metric("Current Drawdown", f"${drawdown.get('current_drawdown', 0):.2f}")
            with col3:
                st.metric("Total Trades", drawdown.get('total_trades', 0))
        else:
            st.info("No risk data available yet.")
    
    # ==================== TAB 4: REPORTS ====================
    with tab4:
        st.subheader("Trading Reports")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Daily Report")
            daily_report = analytics.generate_daily_report()
            
            st.json(daily_report)
        
        with col2:
            st.markdown("### Winning Patterns")
            patterns = analytics.identify_winning_patterns()
            
            if patterns:
                for p in patterns:
                    st.metric(
                        p['pattern'],
                        p['value'],
                        delta=f"${p['pnl']:.2f} ({p['win_rate']}% WR)"
                    )
            else:
                st.info("Not enough data for pattern analysis.")
        
        st.divider()
        
        st.markdown("### Full Text Report")
        report = analytics.generate_summary_report()
        st.code(report, language="text")
        
        # Download button
        st.download_button(
            "📥 Download Report",
            report,
            "trading_report.txt",
            "text/plain"
        )


if __name__ == "__main__":
    main()
