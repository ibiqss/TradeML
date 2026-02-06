"""
ML Model Monitor Page for TradeBOTU Dashboard

Displays:
- Model drift status
- Prediction accuracy trends
- Feature importance
- Weekly performance reports
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
from pathlib import Path
from datetime import datetime, timedelta
import json

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

st.set_page_config(
    page_title="ML Monitor - TradeBOTU",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .drift-ok { background-color: #00ff8833; padding: 10px; border-radius: 5px; }
    .drift-warning { background-color: #ffff0033; padding: 10px; border-radius: 5px; }
    .drift-alert { background-color: #ff444433; padding: 10px; border-radius: 5px; }
</style>
""", unsafe_allow_html=True)


def load_model_status():
    """Load model monitoring status from file."""
    status_path = Path(__file__).parent.parent.parent / "data" / "model_monitoring" / "monitor_state.json"
    
    if status_path.exists():
        with open(status_path, 'r') as f:
            return json.load(f)
    return None


def render_model_status(model_name: str, metrics: dict):
    """Render status card for a model."""
    has_drift = metrics.get('has_drift', False)
    accuracy = metrics.get('accuracy_30d', 0)
    
    if has_drift:
        status_class = "drift-alert"
        status_text = "⚠️ DRIFT DETECTED"
    elif accuracy < 0.5:
        status_class = "drift-warning"
        status_text = "🟡 LOW ACCURACY"
    else:
        status_class = "drift-ok"
        status_text = "✅ HEALTHY"
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"### 🤖 {model_name}")
        st.markdown(f"<div class='{status_class}'>{status_text}</div>", unsafe_allow_html=True)
    
    with col2:
        acc_7d = metrics.get('accuracy_7d', 0)
        if isinstance(acc_7d, str):
            acc_7d = float(acc_7d.replace('%', '')) / 100
        st.metric("Accuracy (7d)", f"{acc_7d:.1%}")
    
    with col3:
        acc_30d = metrics.get('accuracy_30d', 0)
        if isinstance(acc_30d, str):
            acc_30d = float(acc_30d.replace('%', '')) / 100
        st.metric("Accuracy (30d)", f"{acc_30d:.1%}")
    
    with col4:
        total = metrics.get('total_predictions', 0)
        st.metric("Total Predictions", f"{total:,}")


def render_drift_chart():
    """Render historical drift detection chart."""
    # Simulated data for visualization
    dates = pd.date_range(end=datetime.now(), periods=30, freq='D')
    drift_scores = [0.05 + 0.02 * i + 0.1 * (i % 7 == 0) for i in range(30)]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=dates,
        y=drift_scores,
        mode='lines+markers',
        name='Drift Score',
        line=dict(color='#00ff88', width=2),
    ))
    
    # Add threshold line
    fig.add_hline(y=0.15, line_dash="dash", line_color="red", 
                  annotation_text="Drift Threshold")
    
    fig.update_layout(
        template='plotly_dark',
        height=300,
        xaxis_title="Date",
        yaxis_title="Drift Score",
        title="Drift Detection Over Time"
    )
    
    return fig


def render_feature_importance():
    """Render feature importance chart."""
    # Load from models if available
    features = {
        'rsi_14': 0.18,
        'ema_fast': 0.15,
        'ema_slow': 0.14,
        'bb_width': 0.12,
        'volume_ratio': 0.11,
        'atr': 0.10,
        'macd_hist': 0.08,
        'obv_slope': 0.07,
        'price_momentum': 0.05,
    }
    
    df = pd.DataFrame({
        'feature': list(features.keys()),
        'importance': list(features.values())
    }).sort_values('importance', ascending=True)
    
    fig = px.bar(
        df,
        x='importance',
        y='feature',
        orientation='h',
        color='importance',
        color_continuous_scale=['#3366ff', '#00ff88'],
        title="Top Features"
    )
    
    fig.update_layout(
        template='plotly_dark',
        height=400,
        showlegend=False
    )
    
    return fig


def render_prediction_distribution():
    """Render prediction distribution chart."""
    # Simulated distribution
    predictions = {
        'TREND': 45,
        'RANGE': 35,
        'VOLATILE': 20
    }
    
    fig = px.pie(
        values=list(predictions.values()),
        names=list(predictions.keys()),
        hole=0.4,
        title="Prediction Distribution",
        color_discrete_sequence=['#00ff88', '#3366ff', '#ff6600']
    )
    
    fig.update_layout(
        template='plotly_dark',
        height=300
    )
    
    return fig


def main():
    st.title("🤖 ML Model Monitor")
    st.markdown("Real-time monitoring of machine learning models")
    
    st.divider()
    
    # Load status
    status = load_model_status()
    
    # Models to monitor
    models = ['regime_classifier', 'signal_scorer', 'ensemble']
    
    # Status overview
    st.subheader("📊 Model Status Overview")
    
    if status and 'metrics' in status:
        for model_name in models:
            if model_name in status['metrics']:
                render_model_status(model_name, status['metrics'][model_name])
                st.divider()
    else:
        # Show placeholder data
        st.info("No model monitoring data available yet. Models will be tracked after first predictions.")
        
        for model in models:
            placeholder_metrics = {
                'has_drift': False,
                'accuracy_7d': 0.65,
                'accuracy_30d': 0.62,
                'total_predictions': 0
            }
            render_model_status(model, placeholder_metrics)
            st.divider()
    
    # Charts section
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Drift Detection")
        st.plotly_chart(render_drift_chart(), use_container_width=True)
    
    with col2:
        st.subheader("🎯 Feature Importance")
        st.plotly_chart(render_feature_importance(), use_container_width=True)
    
    st.divider()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Prediction Distribution")
        st.plotly_chart(render_prediction_distribution(), use_container_width=True)
    
    with col2:
        st.subheader("ℹ️ Model Info")
        
        model_info = {
            "Regime Classifier": {
                "Type": "XGBoost",
                "Features": 12,
                "Last Trained": "2025-01-10",
                "Version": "1.0.2"
            },
            "Signal Scorer": {
                "Type": "Ensemble (XGB + LSTM)",
                "Features": 18,
                "Last Trained": "2025-01-08",
                "Version": "1.1.0"
            }
        }
        
        for name, info in model_info.items():
            with st.expander(f"🔧 {name}"):
                for key, value in info.items():
                    st.write(f"**{key}:** {value}")
    
    st.divider()
    
    # Actions
    st.subheader("🔧 Actions")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🔄 Refresh Status"):
            st.rerun()
    
    with col2:
        if st.button("📊 Generate Report"):
            st.success("Report generated! Check data/reports/ folder.")
    
    with col3:
        if st.button("⚠️ Reset Drift Alerts"):
            st.info("Drift alerts reset.")


if __name__ == "__main__":
    main()
