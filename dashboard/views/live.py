# -*- coding: utf-8 -*-
"""
Live Performance page — Oracle bot controls, live log streaming, trades.
Uses @st.fragment for log auto-refresh without full page reload.
"""
import streamlit as st
import plotly.graph_objects as go

from dashboard.config import CHART_LAYOUT, EMERALD, LIVE_HISTORY
from dashboard.data_loader import load_optimization_results, load_live_trades
from dashboard.components.metrics import param_table
from dashboard.bot_manager import (
    check_bot_status, start_bot, stop_bot, get_bot_log, deploy_bot_file,
    sync_trade_history,
)


def render():
    """Render the Live Performance page."""
    st.markdown("# Live Trading")
    st.markdown("")

    # ── Bot Controls ──
    _render_bot_controls()
    st.markdown("---")

    # ── Live Log (auto-refreshing fragment) ──
    _render_live_log()
    st.markdown("---")

    # ── Trade Data ──
    df = load_live_trades()
    if df.empty:
        _render_empty_state()
    else:
        _render_stats(df)
        st.markdown("")
        _render_equity(df)
        _render_recent_trades(df)


def _render_bot_controls():
    """Oracle SSH bot controls: status, start, stop, deploy."""
    # Check current status
    status_result = check_bot_status()
    is_running = status_result.success and "RUNNING" in status_result.output

    # Status badge
    if is_running:
        st.markdown(
            '<span class="badge-live">LIVE</span>'
            '<span style="color:#a1a1aa;font-size:0.8rem;margin-left:12px;">'
            'Oracle Cloud · 193.122.51.92 · tmux:bot</span>',
            unsafe_allow_html=True,
        )
    elif status_result.error:
        st.markdown(
            '<span style="display:inline-flex;align-items:center;gap:6px;'
            'background:rgba(248,113,113,0.15);color:#f87171;padding:4px 12px;'
            'border-radius:100px;font-size:0.75rem;font-weight:600;">⚠ BAĞLANTI HATASI</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span style="display:inline-flex;align-items:center;gap:6px;'
            'background:rgba(113,113,122,0.15);color:#71717a;padding:4px 12px;'
            'border-radius:100px;font-size:0.75rem;font-weight:600;letter-spacing:0.04em;'
            'text-transform:uppercase;">STOPPED</span>'
            '<span style="color:#52525b;font-size:0.8rem;margin-left:12px;">'
            'Oracle Cloud · 193.122.51.92</span>',
            unsafe_allow_html=True,
        )

    if status_result.error:
        st.caption(f"SSH Hata: {status_result.error}")

    st.markdown("")

    # Control panel
    st.markdown(
        '<div style="background:rgba(24,24,27,0.65);backdrop-filter:blur(16px);'
        'border:1px solid #27272a;border-radius:16px;padding:20px 24px;">'
        '<span style="font-family:Outfit,sans-serif;font-weight:700;font-size:1.1rem;'
        'color:#fafafa;letter-spacing:-0.02em;">⚡ Oracle Bot Kontrolü</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown("")

    col_mode, col_risk, col_lev, col_actions, col_deploy = st.columns([1.3, 0.8, 0.8, 1.8, 1.3])

    with col_mode:
        mode = st.selectbox(
            "Mod",
            ["DRY-RUN (Güvenli)", "LIVE (Gerçek Para)"],
            index=0,
            disabled=is_running,
        )

    with col_risk:
        risk_val = st.number_input(
            "Risk %", min_value=0.01, max_value=2.0,
            value=0.10, step=0.05, format="%.2f",
            disabled=is_running,
        )

    with col_lev:
        lev_val = st.number_input(
            "Leverage", min_value=1, max_value=20,
            value=5, step=1,
            disabled=is_running,
        )

    with col_actions:
        st.markdown("")  # alignment
        a1, a2 = st.columns(2)

        with a1:
            if not is_running:
                is_live = "LIVE" in mode

                if is_live:
                    if st.button("🚀 Başlat (LIVE)", type="primary"):
                        st.session_state["_confirm_live"] = True

                    if st.session_state.get("_confirm_live"):
                        st.warning("⚠️ GERÇEK PARA riski!")
                        cc1, cc2 = st.columns(2)
                        with cc1:
                            if st.button("✅ Onayla"):
                                with st.spinner("Oracle'a bağlanılıyor..."):
                                    result = start_bot(
                                        live_mode=True,
                                        risk=risk_val / 100,
                                        leverage=int(lev_val),
                                    )
                                st.session_state["_confirm_live"] = False
                                if result.success:
                                    st.success("Bot başlatıldı!")
                                    st.rerun()
                                else:
                                    st.error(f"Hata: {result.error}")
                        with cc2:
                            if st.button("❌ İptal"):
                                st.session_state["_confirm_live"] = False
                                st.rerun()
                else:
                    if st.button("🚀 Başlat", type="primary"):
                        with st.spinner("Oracle'a bağlanılıyor..."):
                            result = start_bot(
                                live_mode=False,
                                risk=risk_val / 100,
                                leverage=int(lev_val),
                            )
                        if result.success:
                            st.success("Bot başlatıldı!")
                            st.rerun()
                        else:
                            st.error(f"Hata: {result.error}")
            else:
                st.button("🚀 Başlat", disabled=True)

        with a2:
            if is_running:
                if st.button("⏹️ Durdur", type="secondary"):
                    with st.spinner("Durduruluyor..."):
                        result = stop_bot()
                    if result.success:
                        st.success("Bot durduruldu")
                        st.rerun()
                    else:
                        st.error(f"Hata: {result.error}")
            else:
                st.button("⏹️ Durdur", disabled=True)

    with col_deploy:
        st.markdown("")  # alignment
        if st.button("📤 Deploy", disabled=is_running,
                      help="Yerel live_botv2.py'ı Oracle'a yükle"):
            with st.spinner("SCP ile yükleniyor..."):
                result = deploy_bot_file()
            if result.success:
                st.success(result.output)
            else:
                st.error(f"Hata: {result.error}")

        st.markdown("")
        if st.button("🔄 Sync PnL", help="Oracle'dan trade geçmişini indir"):
            with st.spinner("Geçmiş indiriliyor..."):
                result = sync_trade_history(LIVE_HISTORY)
            if result.success:
                st.toast("Geçmiş güncellendi!", icon="✅")
                st.rerun()
            else:
                st.error(f"Sync Hatası: {result.error}")


@st.fragment(run_every=5)
def _render_live_log():
    """Auto-refreshing bot log fragment — refreshes every 5s without reloading page."""
    status = check_bot_status()
    is_running = status.success and "RUNNING" in status.output

    if not is_running:
        st.markdown(
            '<div style="background:rgba(24,24,27,0.4);border:1px solid #27272a;'
            'border-radius:12px;padding:16px 20px;color:#52525b;font-size:0.85rem;">'
            '📜 Bot çalışmıyor — log akışı yok</div>',
            unsafe_allow_html=True,
        )
        return

    st.markdown("### 📜 Canlı Log")

    log_result = get_bot_log(lines=50)
    if log_result.success and log_result.output:
        st.code(log_result.output, language="log")
    elif log_result.error:
        st.error(f"Log alınamadı: {log_result.error}")
    else:
        st.caption("Henüz log verisi yok...")


def _render_empty_state():
    """Show placeholder when no live trades exist."""
    st.markdown(
        '<div style="text-align:center;padding:60px 0;">'
        '<p style="font-size:3rem;margin:0;">⏳</p>'
        '<p style="color:#71717a;font-size:1rem;margin-top:12px;">'
        'Henüz trade geçmişi yok.</p>'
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
    st.plotly_chart(fig)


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
        hide_index=True,
    )
