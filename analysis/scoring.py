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

import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


# ============================================================================
# FIXED PARAMS — never optimized, same in live and backtest
# ============================================================================

FIXED_PARAMS = {
    "leverage": 10,
    "risk_per_trade": 0.02,
    "fee_rate": 0.0005,  # Binance Futures taker VIP0 = 0.05%
    "initial_capital": 10_000,
    "loss_streak_trades": 3,  # 3 losses → 2h pause (live parity)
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
    "slippage": 0.0003,
    "slippage_model": "fixed",
    "dual_hit_policy": "conservative",
    "tp_execution_mode": "market",
    "spread_bps": 1.0,
    "funding_rate_per_8h": 0.0002,  # SOL/USDT avg ~0.02% per 8h (realistic median)
    "fixed_size_mode": True,
    "stale_timeout_bars": 0,
    "stale_min_profit": 0.005,
    "partial_close_pct": 999,
    "partial_size": 0,
    "retrace_trigger": 999,
    "retrace_exit_pct": 999,
}

PIPELINE_STRESS_MULTIPLIERS = {
    "fee_rate": 1.5,
    "slippage": 1.5,
    "spread_bps": 2.0,
}


def _apply_live_slippage_feedback(defaults: dict) -> None:
    """Adjust backtest slippage/spread defaults using realized live stats.

    SAFETY: caps applied to prevent poisoning the pipeline with outlier data.
    Max slippage: 0.0010 (10 bps).  Max spread: 3.0 bps.
    Minimum 20 samples required.
    """
    try:
        stats_path = (
            Path(__file__).resolve().parent.parent
            / "logs"
            / "runtime"
            / "slippage_stats.json"
        )
        if not stats_path.exists():
            return
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f) or {}
        avg_pct = float(stats.get("avg_pct", 0.0) or 0.0)
        samples = int(stats.get("samples", 0) or 0)
        if samples < 20 or avg_pct <= 0:
            return

        # avg_pct is in percent units (e.g. 0.03 means 3 bps)
        realized = avg_pct / 100.0
        # Hard caps: never let feedback exceed 5 bps slippage / 2 bps spread
        capped_slip = max(0.0001, min(realized, 0.0005))
        capped_spread = max(0.5, min(avg_pct * 5.0, 2.0))
        defaults["slippage"] = round(capped_slip, 6)
        defaults["spread_bps"] = round(capped_spread, 2)
        logger.info(
            "Applied live slippage feedback: samples=%s avg_pct=%.4f -> slippage=%.6f spread_bps=%.2f",
            samples,
            avg_pct,
            defaults["slippage"],
            defaults["spread_bps"],
        )
    except Exception as e:
        logger.debug(f"Could not apply slippage feedback: {e}")


def get_pipeline_execution_defaults(
    stress: bool = False,
    use_live_feedback: bool = False,
) -> dict:
    """Return the single source-of-truth execution model for pipeline backtests."""
    defaults = dict(PIPELINE_BT_DEFAULTS)
    # Research imports must be deterministic.  Runtime telemetry is applied
    # only when a caller explicitly opts in; importing this module never
    # mutates the process-wide defaults.
    if use_live_feedback:
        _apply_live_slippage_feedback_to(defaults)
    if not use_live_feedback:
        defaults["slippage"] = 0.0005
        defaults["spread_bps"] = 1.5

    if stress:
        defaults["fee_rate"] = round(
            FIXED_PARAMS["fee_rate"] * PIPELINE_STRESS_MULTIPLIERS["fee_rate"], 6
        )
        defaults["slippage"] = round(
            min(defaults["slippage"] * PIPELINE_STRESS_MULTIPLIERS["slippage"], 0.0015),
            6,
        )
        defaults["spread_bps"] = round(
            min(
                defaults["spread_bps"] * PIPELINE_STRESS_MULTIPLIERS["spread_bps"], 6.0
            ),
            2,
        )
    else:
        defaults["fee_rate"] = FIXED_PARAMS["fee_rate"]

    return defaults


def _apply_live_slippage_feedback_to(defaults: dict) -> None:
    """Apply legacy runtime feedback to one caller-owned defaults mapping.

    This adapter is retained for backwards compatibility.  New economic
    research passes an immutable ExecutionCostSnapshot instead.
    """
    _apply_live_slippage_feedback(defaults)


def build_pipeline_backtest(
    combo: dict,
    *,
    stress: bool = False,
    leverage: Optional[int] = None,
    risk_per_trade: Optional[float] = None,
):
    """Build a fully configured backtest instance using pipeline defaults."""
    from analysis.optimized_backtest import OptimizedBacktest

    execution = get_pipeline_execution_defaults(stress=stress)
    return OptimizedBacktest(
        initial_capital=FIXED_PARAMS["initial_capital"],
        risk_per_trade=(
            FIXED_PARAMS["risk_per_trade"] if risk_per_trade is None else risk_per_trade
        ),
        leverage=FIXED_PARAMS["leverage"] if leverage is None else leverage,
        fee_rate=float(execution["fee_rate"]),
        slippage=float(execution["slippage"]),
        slippage_model=str(execution["slippage_model"]),
        dual_hit_policy=str(execution["dual_hit_policy"]),
        tp_execution_mode=str(execution["tp_execution_mode"]),
        spread_bps=float(execution["spread_bps"]),
        funding_rate_per_8h=float(execution["funding_rate_per_8h"]),
        fixed_size_mode=bool(execution["fixed_size_mode"]),
        loss_streak_trades=FIXED_PARAMS["loss_streak_trades"],
        loss_streak_pnl_pct=FIXED_PARAMS["loss_streak_pnl_pct"],
        sl_atr_mult=float(combo.get("hard_stop_loss_atr", execution["sl_atr_mult"])),
        tp_atr_mult=float(combo.get("tp_atr_mult", execution["tp_atr_mult"])),
        trail_start=float(
            combo.get("trailing_activation_atr", execution["trail_start"])
        ),
        trail_mult_low=float(
            combo.get("trailing_step_atr", execution["trail_mult_low"])
        ),
        trail_mult_mid=float(
            combo.get("trailing_step_atr", execution["trail_mult_mid"])
        ),
        trail_mult_high=float(
            combo.get("trailing_step_atr", execution["trail_mult_high"])
        ),
        max_bars=int(combo.get("max_bars", execution["max_bars"])),
        stale_timeout_bars=int(
            combo.get("stale_timeout_bars", execution["stale_timeout_bars"])
        ),
        stale_min_profit=float(
            combo.get("stale_min_profit", execution["stale_min_profit"])
        ),
        partial_close_pct=float(
            combo.get("partial_close_pct", execution["partial_close_pct"])
        ),
        partial_size=float(combo.get("partial_size", execution["partial_size"])),
        retrace_trigger=float(
            combo.get("retrace_trigger", execution["retrace_trigger"])
        ),
        retrace_exit_pct=float(
            combo.get("retrace_exit_pct", execution["retrace_exit_pct"])
        ),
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


# ============================================================================
# UNIFIED SCORE FUNCTION
# ============================================================================


def score_result(result: Optional[dict], n_bars: int = 10000) -> float:
    """Compute composite score — consistent across ALL pipeline phases.

    HARD RULE: A strategy that loses money cannot score above 0.
    This prevents the pipeline from promoting losing strategies.

    Args:
        result: Backtest result dict.
        n_bars: Number of bars in the window (for scaling min_trades).

    Returns:
        Float score, or -999.0 for invalid/rejected results.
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
    min_trades = max(3, int(10 * n_bars / 70000))

    # ── HARD KILLS ──
    if trades < min_trades:
        return -999.0
    if dd > 40.0:
        return -999.0
    # ── PROFITABILITY GATE ──
    # Negative PnL → score is negative (can never be promoted)
    if pnl <= 0:
        # Keep the negative branch finite, continuous, and monotonic: a
        # larger loss must never receive a better score.  Do not hard-cut at
        # -30%, because that created a discontinuity and discarded useful
        # ordering among losing results.  The existing invalid-result and DD
        # hard kills above remain unchanged.
        penalty = -0.10 - 0.05 * (-pnl / 30.0)
        return round(penalty, 6)

    # PF < 1.0 means losing money despite positive PnL% (edge case w/ leverage)
    if pf < 1.0:
        return round(-0.02, 6)

    # ── POSITIVE TERRITORY (only profitable strategies reach here) ──
    pnl_norm = min(pnl / 50.0, 1.0)  # 50% = max credit for research scoring
    sharpe_norm = min(max(sharpe, 0.0) / 4.0, 1.0)  # only positive sharpe rewarded
    pf_norm = min((pf - 1.0) / 2.0, 1.0)  # PF=1 is zero, PF=3 is max
    dd_norm = max(0.0, 1.0 - dd / 25.0)  # lower DD = better
    wr_norm = wr  # 0-1 range already
    trade_norm = min(trades / 100.0, 1.0)  # 100 trades = full credit

    score = (
        0.30 * sharpe_norm
        + 0.20 * pnl_norm
        + 0.20 * pf_norm
        + 0.10 * wr_norm
        + 0.10 * dd_norm
        + 0.10 * trade_norm
    )
    return round(max(score, 0.001), 6)  # floor at tiny positive


# ============================================================================
# SHARED BACKTEST RUNNER — single source of truth
# ============================================================================


def run_combo_backtest(
    df: pd.DataFrame,
    combo: dict,
    stress: bool = False,
    leverage: Optional[int] = None,
    risk_per_trade: Optional[float] = None,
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
                regime_series = (
                    regime_series.replace("any", pd.NA).ffill().fillna("any")
                )

        # Compute signals
        signals = compute_combo_signals(df, combo, regime_series=regime_series)
        signals_dict = {
            ts: sig
            for ts, sig in signals.items()
            if isinstance(sig, str) and sig in ("LONG", "SHORT")
        }

        if len(signals_dict) < 3:
            return None

        bt = build_pipeline_backtest(
            combo,
            stress=stress,
            leverage=leverage,
            risk_per_trade=risk_per_trade,
        )
        bt._external_signals = signals_dict
        result = bt.run(df)

        if result is None or (isinstance(result, dict) and "error" in result):
            return None
        return result

    except Exception as e:
        logger.debug(f"Backtest error: {e}")
        return None
