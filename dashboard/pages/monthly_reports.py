"""
Monthly Reports & Signal Heatmap Page for TradeBOTU Dashboard

Displays:
- Monthly P&L summary
- Signal quality heatmap by hour/strategy
- Performance comparison charts
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sqlite3
from pathlib import Path
from datetime import datetime, timedelta
import calendar

st.set_page_config(
    page_title="Reports - TradeBOTU",
    page_icon="📅",
    layout="wide"
)


def load_trades():
    """Load trades from database."""
    db_path = Path(__file__).parent.parent.parent / "data" / "trades.db"
    
    if db_path.exists():
        try:
            conn = sqlite3.connect(str(db_path))
            df = pd.read_sql_query("""
                SELECT * FROM trades 
                WHERE status = 'closed' AND pnl IS NOT NULL
                ORDER BY exit_time
            """, conn)
            conn.close()
            
            if not df.empty and 'entry_time' in df.columns:
                df['entry_time'] = pd.to_datetime(df['entry_time'])
                df['exit_time'] = pd.to_datetime(df['exit_time'])
                df['month'] = df['entry_time'].dt.to_period('M')
                df['hour'] = df['entry_time'].dt.hour
                df['day_of_week'] = df['entry_time'].dt.day_name()
            
            return df
        except Exception as e:
            st.error(f"Database error: {e}")
    
    return pd.DataFrame()


def generate_sample_data():
    """Generate sample data for demonstration."""
    np.random.seed(42)
    
    dates = pd.date_range(end=datetime.now(), periods=200, freq='4H')
    
    data = []
    for date in dates:
        side = np.random.choice(['long', 'short'])
        strategy = np.random.choice(['momentum', 'mean_reversion', 'breakout'])
        
        # Win rate varies by hour and strategy
        hour_factor = 1.2 if 8 <= date.hour <= 16 else 0.8
        strat_factor = {'momentum': 1.1, 'mean_reversion': 0.9, 'breakout': 1.0}[strategy]
        
        win_prob = 0.5 * hour_factor * strat_factor
        
        if np.random.random() < win_prob:
            pnl = np.random.uniform(50, 250)
        else:
            pnl = -np.random.uniform(30, 120)
        
        data.append({
            'entry_time': date,
            'exit_time': date + timedelta(hours=2),
            'symbol': np.random.choice(['BTCUSDT', 'ETHUSDT', 'SOLUSDT']),
            'side': side,
            'strategy': strategy,
            'pnl': pnl,
            'status': 'closed'
        })
    
    df = pd.DataFrame(data)
    df['month'] = df['entry_time'].dt.to_period('M')
    df['hour'] = df['entry_time'].dt.hour
    df['day_of_week'] = df['entry_time'].dt.day_name()
    
    return df


def render_monthly_summary(df):
    """Render monthly P&L summary."""
    st.subheader("📅 Monthly Performance")
    
    if df.empty:
        st.info("No trade data available.")
        return
    
    monthly = df.groupby('month').agg({
        'pnl': ['sum', 'count', 'mean'],
    }).round(2)
    monthly.columns = ['Total P&L', 'Trades', 'Avg P&L']
    monthly = monthly.reset_index()
    monthly['month'] = monthly['month'].astype(str)
    
    # Add win rate
    monthly['Win Rate'] = df.groupby('month').apply(
        lambda x: (x['pnl'] > 0).sum() / len(x) * 100
    ).values
    
    # Chart
    fig = go.Figure()
    
    colors = ['#00ff88' if x > 0 else '#ff4444' for x in monthly['Total P&L']]
    
    fig.add_trace(go.Bar(
        x=monthly['month'],
        y=monthly['Total P&L'],
        marker_color=colors,
        name='Monthly P&L'
    ))
    
    # Add cumulative line
    monthly['Cumulative'] = monthly['Total P&L'].cumsum()
    
    fig.add_trace(go.Scatter(
        x=monthly['month'],
        y=monthly['Cumulative'],
        mode='lines+markers',
        name='Cumulative',
        yaxis='y2',
        line=dict(color='#ffff00', width=2)
    ))
    
    fig.update_layout(
        template='plotly_dark',
        height=400,
        xaxis_title="Month",
        yaxis_title="Monthly P&L ($)",
        yaxis2=dict(
            title="Cumulative P&L ($)",
            overlaying='y',
            side='right'
        ),
        barmode='group'
    )
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.dataframe(monthly[['month', 'Total P&L', 'Trades', 'Win Rate']], 
                     use_container_width=True, hide_index=True)


def render_signal_heatmap(df):
    """Render signal quality heatmap by hour and strategy."""
    st.subheader("🔥 Signal Quality Heatmap")
    
    if df.empty:
        st.info("No trade data available.")
        return
    
    # Calculate win rate by hour
    hour_stats = df.groupby('hour').apply(
        lambda x: pd.Series({
            'win_rate': (x['pnl'] > 0).sum() / len(x) * 100 if len(x) > 0 else 50,
            'trades': len(x),
            'avg_pnl': x['pnl'].mean()
        })
    ).reset_index()
    
    # Create heatmap data
    heatmap_data = []
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    
    for day in days:
        day_df = df[df['day_of_week'] == day]
        for hour in range(24):
            hour_df = day_df[day_df['hour'] == hour]
            if len(hour_df) > 0:
                win_rate = (hour_df['pnl'] > 0).sum() / len(hour_df) * 100
            else:
                win_rate = 50  # Neutral for no data
            
            heatmap_data.append({
                'day': day,
                'hour': hour,
                'win_rate': win_rate,
                'trades': len(hour_df)
            })
    
    heatmap_df = pd.DataFrame(heatmap_data)
    pivot = heatmap_df.pivot(index='day', columns='hour', values='win_rate')
    pivot = pivot.reindex(days)  # Reorder days
    
    fig = px.imshow(
        pivot,
        labels=dict(x="Hour (UTC)", y="Day", color="Win Rate %"),
        color_continuous_scale=['#ff4444', '#ffff00', '#00ff88'],
        aspect='auto'
    )
    
    fig.update_layout(
        template='plotly_dark',
        height=350,
        title="Win Rate by Day & Hour"
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Strategy heatmap
    if 'strategy' in df.columns:
        st.markdown("### Strategy × Hour Performance")
        
        strategies = df['strategy'].unique()
        strat_heatmap = []
        
        for strat in strategies:
            strat_df = df[df['strategy'] == strat]
            for hour in range(24):
                hour_df = strat_df[strat_df['hour'] == hour]
                if len(hour_df) > 0:
                    win_rate = (hour_df['pnl'] > 0).sum() / len(hour_df) * 100
                else:
                    win_rate = 50
                
                strat_heatmap.append({
                    'strategy': strat,
                    'hour': hour,
                    'win_rate': win_rate
                })
        
        strat_df = pd.DataFrame(strat_heatmap)
        strat_pivot = strat_df.pivot(index='strategy', columns='hour', values='win_rate')
        
        fig2 = px.imshow(
            strat_pivot,
            labels=dict(x="Hour (UTC)", y="Strategy", color="Win Rate %"),
            color_continuous_scale=['#ff4444', '#ffff00', '#00ff88'],
            aspect='auto'
        )
        
        fig2.update_layout(
            template='plotly_dark',
            height=250,
        )
        
        st.plotly_chart(fig2, use_container_width=True)


def render_performance_comparison(df):
    """Render performance comparison charts."""
    st.subheader("📊 Performance Comparison")
    
    if df.empty:
        st.info("No trade data available.")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Strategy comparison
        if 'strategy' in df.columns:
            strat_perf = df.groupby('strategy').agg({
                'pnl': ['sum', 'count', 'mean']
            }).round(2)
            strat_perf.columns = ['Total P&L', 'Trades', 'Avg P&L']
            strat_perf['Win Rate'] = df.groupby('strategy').apply(
                lambda x: (x['pnl'] > 0).sum() / len(x) * 100
            ).values
            strat_perf = strat_perf.reset_index()
            
            fig = px.bar(
                strat_perf,
                x='strategy',
                y='Total P&L',
                color='Win Rate',
                color_continuous_scale=['#ff4444', '#ffff00', '#00ff88'],
                title="Strategy Performance"
            )
            fig.update_layout(template='plotly_dark', height=300)
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Symbol comparison
        if 'symbol' in df.columns:
            symbol_perf = df.groupby('symbol').agg({
                'pnl': ['sum', 'count']
            }).round(2)
            symbol_perf.columns = ['Total P&L', 'Trades']
            symbol_perf = symbol_perf.reset_index()
            
            fig = px.pie(
                symbol_perf,
                values='Trades',
                names='symbol',
                hole=0.4,
                title="Trade Distribution by Symbol"
            )
            fig.update_layout(template='plotly_dark', height=300)
            st.plotly_chart(fig, use_container_width=True)


def render_yearly_calendar(df):
    """Render yearly calendar view of daily P&L."""
    st.subheader("📆 Daily P&L Calendar")
    
    if df.empty:
        st.info("No trade data available.")
        return
    
    # Get daily P&L
    df['date'] = df['entry_time'].dt.date
    daily_pnl = df.groupby('date')['pnl'].sum().reset_index()
    daily_pnl['date'] = pd.to_datetime(daily_pnl['date'])
    daily_pnl['day'] = daily_pnl['date'].dt.dayofweek
    daily_pnl['week'] = daily_pnl['date'].dt.isocalendar().week
    
    # Create heatmap for recent 12 weeks
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=daily_pnl['date'],
        y=daily_pnl['pnl'],
        mode='markers',
        marker=dict(
            size=15,
            color=daily_pnl['pnl'],
            colorscale=['#ff4444', '#ffff00', '#00ff88'],
            showscale=True
        ),
        text=[f"${p:+,.0f}" for p in daily_pnl['pnl']],
        hovertemplate="<b>%{x}</b><br>P&L: %{text}<extra></extra>"
    ))
    
    fig.update_layout(
        template='plotly_dark',
        height=250,
        xaxis_title="Date",
        yaxis_title="Daily P&L ($)"
    )
    
    st.plotly_chart(fig, use_container_width=True)


def main():
    st.title("📅 Monthly Reports & Signal Heatmap")
    st.markdown("Detailed performance analysis by time and strategy")
    
    st.divider()
    
    # Load data
    df = load_trades()
    
    if df.empty:
        st.warning("No trade data in database. Using sample data for demonstration.")
        df = generate_sample_data()
    
    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📅 Monthly Summary",
        "🔥 Signal Heatmap",
        "📊 Comparison",
        "📆 Calendar"
    ])
    
    with tab1:
        render_monthly_summary(df)
    
    with tab2:
        render_signal_heatmap(df)
    
    with tab3:
        render_performance_comparison(df)
    
    with tab4:
        render_yearly_calendar(df)
    
    # Export section
    st.divider()
    st.subheader("📥 Export Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📊 Export Monthly Report (CSV)"):
            if not df.empty:
                monthly = df.groupby('month').agg({
                    'pnl': ['sum', 'count', 'mean'],
                }).round(2)
                monthly.columns = ['Total_PnL', 'Trades', 'Avg_PnL']
                csv = monthly.to_csv()
                st.download_button(
                    "Download CSV",
                    csv,
                    "monthly_report.csv",
                    "text/csv"
                )
    
    with col2:
        if st.button("📈 Export Full Trade Data"):
            if not df.empty:
                csv = df.to_csv(index=False)
                st.download_button(
                    "Download CSV",
                    csv,
                    "all_trades.csv",
                    "text/csv"
                )


if __name__ == "__main__":
    main()
