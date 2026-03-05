# -*- coding: utf-8 -*-
"""
Shared Scoring & Constants — Single source of truth for the entire pipeline.
=============================================================================
All pipeline components (signal_screener, combo_builder, parameter_optimizer,
walk_forward_validator) MUST import from here to ensure consistency.

Usage:
    from analysis.scoring import score_result, FIXED_PARAMS, PIPELINE_BT_DEFAULTS
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


# ============================================================================
# FIXED PARAMS — never optimized, same in live and backtest
# ============================================================================

FIXED_PARAMS = {
    "leverage": 10,
    "risk_per_trade": 0.02,
    "fee_rate": 0.001,     # Binance Futures taker (conservative)
    "initial_capital": 10_000,
    "loss_streak_trades": 3,      # 3 losses → 2h pause (live parity)
    "loss_streak_pnl_pct": -22,
}


# ============================================================================
# DEFAULT BACKTEST PARAMS — used when combo doesn't specify exit params
# ============================================================================

PIPELINE_BT_DEFAULTS = {
    "sl_atr_mult": 2.5,
    "tp_atr_mult": 4.0,
    "trail_start": 2.5,
    "trail_mult_low": 0.5,
    "trail_mult_mid": 0.5,
    "trail_mult_high": 0.5,
    "max_bars": 30,
    "slippage": 0.0005,
    "slippage_model": "fixed",
    "dual_hit_policy": "conservative",
    "spread_bps": 1.5,
    "funding_rate_per_8h": 0.0001,
    "fixed_size_mode": True,
    "stale_timeout_bars": 0,
    "partial_close_pct": 999,
    "partial_size": 0,
    "retrace_trigger": 999,
    "retrace_exit_pct": 999,
}


# ============================================================================
# UNIFIED SCORE FUNCTION
# ============================================================================

def score_result(result: Optional[dict], n_bars: int = 10000) -> float:
    """Compute composite score — consistent across ALL pipeline phases.

    Args:
        result: Backtest result dict.
        n_bars: Number of bars in the window (for scaling min_trades).

    Returns:
        Float score in [0, 1] range, or -999.0 for invalid results.
    """
    if result is None:
        return -999.0

    sharpe = float(result.get("sharpe_ratio", 0.0))
    wr = float(result.get("win_rate", 0.0)) / 100.0
    pnl = float(result.get("total_pnl_pct", 0.0))
    dd = float(result.get("max_drawdown", 100.0))
    pf = float(result.get("profit_factor", 0.0))
    trades = int(result.get("total_trades", 0))

    # Scale min trades: ~20 per 70k bars → proportional
    min_trades = max(3, int(20 * n_bars / 70000))
    if trades < min_trades or dd > 45.0:
        return -999.0

    # Cap PnL at 500% to reduce overfitting while differentiating strong combos
    pnl_capped = min(pnl, 500.0) / 500.0

    # Balanced composite
    score = (
        0.30 * min(sharpe / 5.0, 1.0)
        + 0.20 * pnl_capped
        + 0.15 * wr
        + 0.15 * min(pf / 3.0, 1.0)
        + 0.10 * max(0, 1.0 - dd / 30.0)
        + 0.10 * min(trades / 500.0, 1.0)
    )
    return round(score, 6)


# ============================================================================
# SHARED BACKTEST RUNNER — single source of truth
# ============================================================================

def run_combo_backtest(
    df: pd.DataFrame,
    combo: dict,
    stress: bool = False,
) -> Optional[dict]:
    """Run backtest for a combo using FIXED_PARAMS.

    ALL validators (walk-forward, monte carlo, optimizer) MUST use this
    instead of rolling their own backtest runner.

    Args:
        df: OHLCV DataFrame.
        combo: Strategy combo dict with signal and exit params.
        stress: If True, use harsher execution params (2x fee, 2x slippage).

    Returns:
        Backtest result dict, or None if failed.
    """
    # Lazy imports to avoid circular dependencies
    from analysis.optimized_backtest import OptimizedBacktest
    from ml.indicator_signals import compute_combo_signals
    from ml.regime_detector import RegimeDetector

    try:
        # Regime detection
        regime_series: Optional[pd.Series] = None
        target = combo.get("regime_target", "any")
        if target != "any":
            detector = RegimeDetector()
            history = detector.detect_history(df, step=4)
            if history:
                regime_series = pd.Series("any", index=df.index, dtype=object)
                for ts, snap in history:
                    if ts in regime_series.index:
                        regime_series.loc[ts] = snap.regime
                regime_series = regime_series.replace("any", pd.NA).ffill().fillna("any")

        # Compute signals
        signals = compute_combo_signals(df, combo, regime_series=regime_series)
        signals_dict = {
            ts: sig for ts, sig in signals.items()
            if isinstance(sig, str) and sig in ("LONG", "SHORT")
        }

        if len(signals_dict) < 3:
            return None

        # Stress mode: higher fees and slippage
        fee = 0.0015 if stress else FIXED_PARAMS["fee_rate"]
        slip = 0.001 if stress else 0.0005
        spread = 3.0 if stress else 1.5

        bt = OptimizedBacktest(
            initial_capital=FIXED_PARAMS["initial_capital"],
            risk_per_trade=FIXED_PARAMS["risk_per_trade"],
            leverage=FIXED_PARAMS["leverage"],
            fee_rate=fee,
            slippage=slip,
            slippage_model="fixed",
            dual_hit_policy="conservative",
            spread_bps=spread,
            funding_rate_per_8h=0.0001,
            fixed_size_mode=True,
            loss_streak_trades=FIXED_PARAMS["loss_streak_trades"],
            loss_streak_pnl_pct=FIXED_PARAMS["loss_streak_pnl_pct"],
            # Exit params from combo
            sl_atr_mult=float(combo.get("hard_stop_loss_atr", 2.5)),
            tp_atr_mult=float(combo.get("tp_atr_mult", 4.0)),
            trail_start=float(combo.get("trailing_activation_atr", 2.5)),
            trail_mult_low=float(combo.get("trailing_step_atr", 0.5)),
            trail_mult_mid=float(combo.get("trailing_step_atr", 0.5)),
            trail_mult_high=float(combo.get("trailing_step_atr", 0.5)),
            max_bars=int(combo.get("max_bars", 30)),
            stale_timeout_bars=int(combo.get("stale_timeout_bars", 0)),
            stale_min_profit=float(combo.get("stale_min_profit", 0.003)),
            partial_close_pct=float(combo.get("partial_close_pct", 999)),
            partial_size=float(combo.get("partial_size", 0)),
            retrace_trigger=float(combo.get("retrace_trigger", 999)),
            retrace_exit_pct=float(combo.get("retrace_exit_pct", 999)),
            # Entry quality filters
            filter_volume_confirm=bool(combo.get("filter_volume_confirm", False)),
            filter_volume_min_ratio=float(combo.get("filter_volume_min_ratio", 0.8)),
            filter_wick_rejection=bool(combo.get("filter_wick_rejection", False)),
            filter_wick_min_pct=float(combo.get("filter_wick_min_pct", 0.15)),
            filter_body_quality=bool(combo.get("filter_body_quality", False)),
            filter_body_min_ratio=float(combo.get("filter_body_min_ratio", 0.15)),
            filter_body_max_ratio=float(combo.get("filter_body_max_ratio", 0.85)),
            filter_atr_regime=bool(combo.get("filter_atr_regime", False)),
            filter_atr_min_ratio=float(combo.get("filter_atr_min_ratio", 0.5)),
            filter_atr_max_ratio=float(combo.get("filter_atr_max_ratio", 2.5)),
            filter_rsi_guard=bool(combo.get("filter_rsi_guard", False)),
            filter_rsi_ob=float(combo.get("filter_rsi_ob", 75.0)),
            filter_rsi_os=float(combo.get("filter_rsi_os", 25.0)),
            exit_vol_dryup=bool(combo.get("exit_vol_dryup", False)),
            exit_vol_dryup_ratio=float(combo.get("exit_vol_dryup_ratio", 0.4)),
            exit_vol_dryup_lookback=int(combo.get("exit_vol_dryup_lookback", 5)),
            exit_mom_fade=bool(combo.get("exit_mom_fade", False)),
            exit_mom_fade_threshold=float(combo.get("exit_mom_fade_threshold", 0.002)),
            exit_mom_fade_min_bars=int(combo.get("exit_mom_fade_min_bars", 10)),
        )
        bt._external_signals = signals_dict
        result = bt.run(df)

        if result is None or (isinstance(result, dict) and "error" in result):
            return None
        return result

    except Exception as e:
        logger.debug(f"Backtest error: {e}")
        return None
