# -*- coding: utf-8 -*-
"""
Metric display components.
"""
import streamlit as st


def hero_metric(label: str, value: str, color: str = "#10b981") -> None:
    """Render a large hero-style metric."""
    st.markdown(
        f'<div style="margin-top:12px;">'
        f'<span style="font-family:Outfit,sans-serif;font-size:3.2rem;font-weight:800;'
        f'letter-spacing:-0.03em;color:{color};">{value}</span>'
        f'<br><span style="color:#71717a;font-size:0.82rem;text-transform:uppercase;'
        f'letter-spacing:0.08em;">{label}</span></div>',
        unsafe_allow_html=True,
    )


def param_table(params: dict) -> None:
    """Render parameters as a compact 3-column table."""
    items = list(params.items())
    n = len(items)
    third = n // 3 + 1
    cols = st.columns(3)
    for col, chunk in zip(cols, [items[:third], items[third:2*third], items[2*third:]]):
        with col:
            for k, v in chunk:
                formatted = f"{v:.4f}" if isinstance(v, float) else str(v)
                st.markdown(
                    f'<div class="param-row">'
                    f'<span class="param-key">{k}</span>'
                    f'<span class="param-val">{formatted}</span></div>',
                    unsafe_allow_html=True,
                )
