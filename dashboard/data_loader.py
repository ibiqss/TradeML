# -*- coding: utf-8 -*-
"""
Cached data loading for dashboard.
"""

import json

import pandas as pd
import streamlit as st

from dashboard.config import RESULTS_PATH, TRADES_CSV, LIVE_HISTORY, LIVE_HISTORY_LEGACY


@st.cache_data(ttl=30)
def load_optimization_results() -> dict | None:
    """Load optimization_results.json."""
    if not RESULTS_PATH.exists():
        return None
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


@st.cache_data(ttl=30)
def load_backtest_trades() -> pd.DataFrame:
    """Load and enrich backtest trade CSV."""
    if not TRADES_CSV.exists():
        return pd.DataFrame()

    df = pd.read_csv(TRADES_CSV)
    df["entry_time"] = pd.to_datetime(df["entry_time"])
    df["exit_time"] = pd.to_datetime(df["exit_time"])
    df["pnl"] = pd.to_numeric(df["pnl"], errors="coerce")
    df["pnl_pct_num"] = df["pnl_pct"].astype(str).str.rstrip("%").astype(float)
    df["duration_min"] = (df["exit_time"] - df["entry_time"]).dt.total_seconds() / 60
    df["date"] = df["exit_time"].dt.date
    df["hour"] = df["entry_time"].dt.hour
    df["is_win"] = df["pnl"] > 0
    return df


@st.cache_data(ttl=10)
def load_live_trades() -> pd.DataFrame:
    """Load live trade history JSON."""
    history_path = LIVE_HISTORY if LIVE_HISTORY.exists() else LIVE_HISTORY_LEGACY
    if not history_path.exists():
        return pd.DataFrame()
    try:
        data = json.loads(history_path.read_text(encoding="utf-8"))
        trades = data if isinstance(data, list) else data.get("trades", [])
        if not trades:
            return pd.DataFrame()
        df = pd.DataFrame(trades)
        for col in ("entry_time", "exit_time"):
            try:
                df[col] = pd.to_datetime(df[col], format="mixed", errors="coerce")
            except Exception:
                # Fallback for older pandas versions
                df[col] = pd.to_datetime(df[col], errors="coerce")
        if "pnl" in df.columns:
            df["pnl"] = pd.to_numeric(df["pnl"], errors="coerce")
        return df
    except Exception:
        return pd.DataFrame()
