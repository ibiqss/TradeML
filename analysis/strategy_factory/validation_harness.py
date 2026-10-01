# -*- coding: utf-8 -*-
"""Executable validation bridge for strategy blueprints.

This module is intentionally narrow: it turns one complete blueprint into
external signals, runs the existing optimized backtest, and emits the validation
metrics consumed by the 1h workbench. It does not create live configs,
approved strategies, or strategy candidates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evidence_ledger import utc_run_id, write_manifest  # noqa: E402
from analysis.feature_layer import build_feature_frame  # noqa: E402
from analysis.futures_context_features import add_futures_context  # noqa: E402
from analysis.microstructure_features import add_microstructure_context  # noqa: E402
from analysis.optimized_backtest import OptimizedBacktest  # noqa: E402
from analysis.backtest_discipline import (  # noqa: E402
    audit_trade_ledger,
    build_backtest_discipline_pack,
    execution_model_snapshot,
)
from analysis.strategy_factory.blueprint import (  # noqa: E402
    STANDARD_VALIDATION_GATES,
    evaluate_validation_gates,
    load_blueprint,
    validate_blueprint,
)
from analysis.strategy_factory.mechanism import (  # noqa: E402
    BLOCKED_NO_MECHANISM_REVIEW,
    NextAction,
    load_mechanisms,
)
from analysis.strategy_factory.research_contracts import (  # noqa: E402
    active_mechanism_hashes,
    validate_report_contract,
)
from analysis.strategy_factory.residual_alpha import (  # noqa: E402
    build_residual_frame,
    generate_residual_mean_reversion_signals,
)
from analysis.strategy_factory.mechanism_diagnostics import (  # noqa: E402
    build_large_flow_breakout_trap_reversal_delayed_events,
    build_premium_breakout_acceptance_events,
)
from data.historical_loader import load_historical_ohlcv  # noqa: E402


DEFAULT_BLUEPRINT_DIR = Path("analysis/strategy_factory/blueprints")
DEFAULT_MECHANISM_DIR = Path("analysis/strategy_factory/mechanisms")
DEFAULT_REPORT_DIR = Path("analysis/reports")
DEFAULT_DIAGNOSTICS_REPORT = Path("analysis/reports/mechanism_diagnostics_report.json")
ALLOWED_MECHANISM_ACTIONS = {
    NextAction.BLUEPRINT_READY.value,
    NextAction.REGIME_CONDITIONAL.value,
}
SUPPORTED_BLUEPRINTS = {
    "large_flow_breakout_trap_reversal_delayed",
    "premium_breakout_acceptance_downtrend_short",
    "premium_breakout_acceptance_downtrend_short_followthrough_1bar",
    "session_range_reversion_limit",
    "volatility_compression_expansion",
    "sol_btc_eth_residual_mean_reversion",
}


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if not np.isfinite(value):
            return None
        return value
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, pd.Series):
        return value.to_dict()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _ensure_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        if out["timestamp"].isna().any():
            raise ValueError("feature timestamps contain invalid values")
        out = out.set_index("timestamp")
    out.index = pd.to_datetime(out.index)
    if out.index.isna().any():
        raise ValueError("feature index contains invalid timestamps")
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    if not out.index.is_unique:
        raise ValueError("feature index must be unique")
    if not out.index.is_monotonic_increasing:
        raise ValueError("feature index must be chronologically sorted")
    return out


def load_feature_frame(
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    timeframe: str = "1h",
) -> pd.DataFrame:
    raw = load_historical_ohlcv(symbol, Path(data_dir), timeframe=timeframe, index=True)
    features = build_feature_frame(raw)
    with_futures = add_futures_context(features, symbol=symbol)
    return add_microstructure_context(with_futures, symbol=symbol)


def build_session_range_frame(features: pd.DataFrame) -> pd.DataFrame:
    """Add causal dynamic range levels used by the session reversion blueprint."""

    frame = _ensure_index(features)
    out = frame.copy()
    prior_high = out["high"].shift(1).rolling(96, min_periods=48).max()
    prior_low = out["low"].shift(1).rolling(96, min_periods=48).min()
    width = (prior_high - prior_low).replace(0, np.nan)

    out["range_high_96"] = prior_high
    out["range_low_96"] = prior_low
    out["range_mid_96"] = (prior_high + prior_low) / 2.0
    out["band_position_96"] = ((out["close"] - prior_low) / width).clip(0.0, 1.0)
    out["dist_to_range_high_atr"] = (prior_high - out["close"]) / out["atr_14"].replace(0, np.nan)
    out["dist_to_range_low_atr"] = (out["close"] - prior_low) / out["atr_14"].replace(0, np.nan)

    pseudo_range = (
        out["ema_50_slope_12_pct"].abs().le(0.08)
        & out["atr_pct_rank_200"].le(0.65)
        & out["range_expansion_ratio"].le(1.35)
    )
    regime = out["trend_regime_bucket"].eq("range") | pseudo_range
    veto = (
        out["rvol_bucket"].eq("surge")
        | out["range_expansion_ratio"].gt(1.60)
        | out["atr_regime_bucket"].eq("extreme")
        | out["atr_pct_rank_200"].gt(0.80)
    )
    out["session_range_regime_ok"] = regime.fillna(False)
    out["session_range_veto"] = veto.fillna(True)

    out["lower_sweep_reclaim"] = (
        out["low"].le(out["range_low_96"])
        & out["close"].gt(out["range_low_96"])
        & out["close_location_pct"].ge(0.55)
    ).fillna(False)
    out["upper_sweep_reject"] = (
        out["high"].ge(out["range_high_96"])
        & out["close"].lt(out["range_high_96"])
        & out["close_location_pct"].le(0.45)
    ).fillna(False)
    return out


def generate_session_range_signals(frame: pd.DataFrame) -> pd.Series:
    """Generate deterministic LONG/SHORT signals for the range reversion blueprint."""

    out = build_session_range_frame(frame)
    tradable = out["session_range_regime_ok"] & ~out["session_range_veto"]
    lower_edge = out["band_position_96"].le(0.30) | out["dist_to_range_low_atr"].le(0.40)
    upper_edge = out["band_position_96"].ge(0.70) | out["dist_to_range_high_atr"].le(0.40)

    long_ok = (
        tradable
        & out["lower_sweep_reclaim"]
        & lower_edge
        & out["vwap_z_96"].le(0.25)
        & out["sell_absorption_score"].ge(0.10)
    )
    short_ok = (
        tradable
        & out["upper_sweep_reject"]
        & upper_edge
        & out["vwap_z_96"].ge(-0.25)
        & out["buy_absorption_score"].ge(0.10)
    )

    signals = pd.Series(index=out.index, dtype=object)
    signals.loc[long_ok & ~short_ok] = "LONG"
    signals.loc[short_ok & ~long_ok] = "SHORT"
    return signals


def build_compression_frame(features: pd.DataFrame) -> pd.DataFrame:
    """Add causal compression box fields for the expansion blueprint."""

    frame = _ensure_index(features)
    out = frame.copy()
    prior_high = out["high"].shift(1).rolling(32, min_periods=16).max()
    prior_low = out["low"].shift(1).rolling(32, min_periods=16).min()
    compression_state = (
        out["atr_pct_rank_200"].le(0.25)
        & out["range_expansion_ratio"].le(0.90)
        & out["rvol_20"].le(1.00)
    )
    recent_compression = compression_state.shift(1).rolling(8, min_periods=1).max().fillna(0).astype(bool)
    veto = out["atr_regime_bucket"].eq("extreme") | out["atr_pct_rank_200"].gt(0.90)

    out["compression_box_high_32"] = prior_high
    out["compression_box_low_32"] = prior_low
    out["compression_state"] = compression_state.fillna(False)
    out["recent_compression"] = recent_compression
    out["compression_expansion_veto"] = veto.fillna(True)
    out["expansion_release_up"] = (
        recent_compression
        & ~out["compression_expansion_veto"]
        & out["close"].gt(prior_high)
        & out["range_expansion_ratio"].ge(1.20)
        & out["rvol_20"].ge(1.10)
        & out["close_location_pct"].ge(0.60)
        & out["delta_ratio"].ge(-0.05)
    ).fillna(False)
    out["expansion_release_down"] = (
        recent_compression
        & ~out["compression_expansion_veto"]
        & out["close"].lt(prior_low)
        & out["range_expansion_ratio"].ge(1.20)
        & out["rvol_20"].ge(1.10)
        & out["close_location_pct"].le(0.40)
        & out["delta_ratio"].le(0.05)
    ).fillna(False)
    return out


def generate_volatility_compression_signals(frame: pd.DataFrame) -> pd.Series:
    """Generate LONG/SHORT signals for causal compression-release events."""

    out = build_compression_frame(frame)
    long_ok = out["expansion_release_up"]
    short_ok = out["expansion_release_down"]

    signals = pd.Series(index=out.index, dtype=object)
    signals.loc[long_ok & ~short_ok] = "LONG"
    signals.loc[short_ok & ~long_ok] = "SHORT"
    return signals


def generate_residual_blueprint_signals(
    features: pd.DataFrame,
    *,
    data_dir: str | Path = "data/historical",
) -> pd.Series:
    btc = load_historical_ohlcv("BTC", Path(data_dir), timeframe="1h", index=True)
    eth = load_historical_ohlcv("ETH", Path(data_dir), timeframe="1h", index=True)
    residual = build_residual_frame(features, btc, eth)
    return generate_residual_mean_reversion_signals(residual)


def generate_premium_breakout_acceptance_downtrend_short_signals(
    features: pd.DataFrame,
    *,
    delay_bars: int = 0,
) -> pd.Series:
    """Freeze the REGIME_CONDITIONAL diagnostic into one validation signal set."""

    frame = _ensure_index(features)
    events = build_premium_breakout_acceptance_events(frame)
    downtrend = frame.get("trend_regime_bucket", pd.Series("", index=frame.index)).astype(str).eq("downtrend")
    short_side = events.astype(str).eq("SHORT")
    signals = events.where(downtrend & short_side)
    if delay_bars > 0:
        signals = signals.shift(int(delay_bars))
    return signals


def generate_blueprint_signals(
    features: pd.DataFrame,
    blueprint: dict[str, Any],
    *,
    data_dir: str | Path = "data/historical",
) -> pd.Series:
    blueprint_id = str(blueprint.get("id", ""))
    if blueprint_id == "large_flow_breakout_trap_reversal_delayed":
        return build_large_flow_breakout_trap_reversal_delayed_events(features)
    if blueprint_id == "premium_breakout_acceptance_downtrend_short":
        return generate_premium_breakout_acceptance_downtrend_short_signals(features)
    if blueprint_id == "premium_breakout_acceptance_downtrend_short_followthrough_1bar":
        return generate_premium_breakout_acceptance_downtrend_short_signals(features, delay_bars=1)
    if blueprint_id == "session_range_reversion_limit":
        return generate_session_range_signals(features)
    if blueprint_id == "volatility_compression_expansion":
        return generate_volatility_compression_signals(features)
    if blueprint_id == "sol_btc_eth_residual_mean_reversion":
        return generate_residual_blueprint_signals(features, data_dir=data_dir)
    return pd.Series(index=_ensure_index(features).index, dtype=object)


def load_mechanism_diagnostics(
    mechanism_id: str,
    diagnostics_report_path: str | Path = DEFAULT_DIAGNOSTICS_REPORT,
) -> dict[str, Any] | None:
    path = Path(diagnostics_report_path)
    if not path.exists():
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    ok, _reason = validate_report_contract(report, "mechanism_diagnostics_v1", timeframe="1h")
    if not ok:
        return None
    for row in report.get("diagnostics", []):
        if str(row.get("mechanism_id")) == str(mechanism_id):
            return row if isinstance(row, dict) else None
    return None


def mechanism_gate_result(
    blueprint: dict[str, Any],
    diagnostics_report_path: str | Path = DEFAULT_DIAGNOSTICS_REPORT,
    mechanism_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    mechanism_id = str(blueprint.get("mechanism_id", "") or "")
    if not mechanism_id:
        return {
            "allowed": False,
            "mechanism_id": None,
            "mechanism_review_status": "missing",
            "diagnostics_status": "missing",
            "reason": BLOCKED_NO_MECHANISM_REVIEW,
        }

    diagnostics = load_mechanism_diagnostics(mechanism_id, diagnostics_report_path)
    if not diagnostics:
        return {
            "allowed": False,
            "mechanism_id": mechanism_id,
            "mechanism_review_status": "missing",
            "diagnostics_status": "missing",
            "reason": BLOCKED_NO_MECHANISM_REVIEW,
        }
    expected_hash = (mechanism_hashes or {}).get(mechanism_id)
    blueprint_hash = blueprint.get("mechanism_sha256")
    if expected_hash and blueprint_hash != expected_hash:
        return {
            "allowed": False,
            "mechanism_id": mechanism_id,
            "mechanism_review_status": "hash_mismatch",
            "diagnostics_status": "hash_mismatch",
            "reason": "BLUEPRINT_MECHANISM_SHA256_MISMATCH",
            "expected_mechanism_sha256": expected_hash,
            "blueprint_mechanism_sha256": blueprint_hash,
        }
    diagnostics_hash = diagnostics.get("mechanism_sha256")
    if expected_hash and diagnostics_hash != expected_hash:
        return {
            "allowed": False,
            "mechanism_id": mechanism_id,
            "mechanism_review_status": "hash_mismatch",
            "diagnostics_status": "hash_mismatch",
            "reason": "STALE_MECHANISM_DIAGNOSTICS_HASH_MISMATCH",
            "expected_mechanism_sha256": expected_hash,
            "diagnostics_mechanism_sha256": diagnostics_hash,
        }

    next_action = str(diagnostics.get("next_action", ""))
    allowed = next_action in ALLOWED_MECHANISM_ACTIONS
    return {
        "allowed": allowed,
        "mechanism_id": mechanism_id,
        "mechanism_review_status": next_action,
        "diagnostics_status": next_action,
        "reason": "MECHANISM_GATE_PASSED"
        if allowed
        else "MECHANISM_NOT_BLUEPRINT_READY",
    }


def signals_to_external_dict(signals: pd.Series) -> dict[pd.Timestamp, str]:
    if not isinstance(signals, pd.Series):
        raise ValueError("external signals must be a pandas Series")
    clean = signals.dropna()
    if not clean.astype(str).isin({"LONG", "SHORT"}).all():
        raise ValueError("external signals must contain only LONG/SHORT values")
    return {pd.Timestamp(idx): str(side) for idx, side in clean.items()}


def range_snap_backtest_params(stress: bool = False) -> dict[str, Any]:
    params: dict[str, Any] = {
        "initial_capital": 100.0,
        "fixed_size_mode": True,
        "sl_atr_mult": 1.2,
        "tp_atr_mult": 1.25,
        "risk_per_trade": 0.02,
        "fee_rate": 0.0005,
        "maker_fee_rate": 0.0002,
        "taker_fee_rate": 0.0005,
        "slippage": 0.0005,
        "slippage_model": "dynamic",
        "min_slippage": 0.0002,
        "max_slippage": 0.0025,
        "spread_bps": 2.0,
        "leverage": 10,
        "max_bars": 12,
        "partial_close_pct": 999.0,
        "trail_start": 999.0,
        "retrace_trigger": 999.0,
        "stale_timeout_bars": 0,
        "tp_execution_mode": "market",
        "reject_on_min_notional": False,
    }
    if stress:
        params.update(
            {
                "fee_rate": 0.0007,
                "taker_fee_rate": 0.0007,
                "slippage": 0.0010,
                "min_slippage": 0.0005,
                "max_slippage": 0.0040,
                "spread_bps": 4.0,
            }
        )
    return params


def expansion_backtest_params(stress: bool = False) -> dict[str, Any]:
    params = range_snap_backtest_params(stress=stress)
    params.update(
        {
            "sl_atr_mult": 1.45,
            "tp_atr_mult": 2.10,
            "max_bars": 16,
            "stale_timeout_bars": 0,
            "trail_start": 999.0,
            "retrace_trigger": 999.0,
        }
    )
    return params


def backtest_params_for_blueprint(blueprint_id: str, stress: bool = False) -> dict[str, Any]:
    if blueprint_id in {
        "premium_breakout_acceptance_downtrend_short",
        "premium_breakout_acceptance_downtrend_short_followthrough_1bar",
    }:
        params = range_snap_backtest_params(stress=stress)
        params.update(
            {
                "risk_per_trade": 0.015,
                "sl_atr_mult": 1.40,
                "tp_atr_mult": 999.0,
                "max_bars": 32,
                "stale_timeout_bars": 0,
                "trail_start": 999.0,
                "retrace_trigger": 999.0,
                "filter_rsi_guard": False,
            }
        )
        return params
    if blueprint_id == "large_flow_breakout_trap_reversal_delayed":
        params = range_snap_backtest_params(stress=stress)
        params.update(
            {
                "risk_per_trade": 0.015,
                "sl_atr_mult": 1.55,
                "tp_atr_mult": 999.0,
                "max_bars": 16,
                "stale_timeout_bars": 0,
                "trail_start": 999.0,
                "retrace_trigger": 999.0,
                "filter_rsi_guard": False,
            }
        )
        return params
    if blueprint_id == "volatility_compression_expansion":
        return expansion_backtest_params(stress=stress)
    if blueprint_id == "sol_btc_eth_residual_mean_reversion":
        params = range_snap_backtest_params(stress=stress)
        params.update(
            {
                "risk_per_trade": 0.015,
                "sl_atr_mult": 1.35,
                "tp_atr_mult": 1.20,
                "max_bars": 16,
                "stale_timeout_bars": 8,
                "stale_min_profit": 0.001,
                "filter_rsi_guard": False,
            }
        )
        return params
    return range_snap_backtest_params(stress=stress)


def run_external_backtest(
    features: pd.DataFrame,
    signals: pd.Series,
    *,
    stress: bool = False,
    blueprint_id: str = "session_range_reversion_limit",
    param_overrides: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    params = backtest_params_for_blueprint(blueprint_id, stress=stress)
    if param_overrides:
        params.update(param_overrides)
    bt = OptimizedBacktest(**params)
    bt._external_signals = signals_to_external_dict(signals)
    result = bt.run(_ensure_index(features))
    trades = result.get("trades") if isinstance(result, dict) else None
    if isinstance(trades, pd.DataFrame):
        trade_frame = trades.copy()
        result = {k: v for k, v in result.items() if k != "trades"}
    else:
        trade_frame = pd.DataFrame()
    return result, trade_frame


def execution_scenario_overrides(base_params: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Adversarial execution scenarios for one frozen signal set."""

    return {
        "base": {},
        "stress_costs": {
            "fee_rate": 0.0008,
            "taker_fee_rate": 0.0008,
            "slippage": max(float(base_params.get("slippage", 0.0005)) * 2.0, 0.0010),
            "min_slippage": max(float(base_params.get("min_slippage", 0.0002)) * 2.0, 0.0005),
            "max_slippage": max(float(base_params.get("max_slippage", 0.0025)), 0.0040),
            "spread_bps": max(float(base_params.get("spread_bps", 2.0)) * 2.0, 4.0),
        },
        "latency_1bar": {"entry_latency_bars": 1},
        "tp_requires_through_5bps": {
            "tp_fill_mode": "through",
            "tp_fill_buffer_bps": 5.0,
        },
    }


def evaluate_execution_scenario_matrix(
    features: pd.DataFrame,
    signals: pd.Series,
    *,
    blueprint_id: str = "session_range_reversion_limit",
) -> dict[str, Any]:
    """Run hostile execution variants; no signal or parameter optimization."""

    base_params = backtest_params_for_blueprint(blueprint_id, stress=False)
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    base_closed_trades = 0
    for name, overrides in execution_scenario_overrides(base_params).items():
        result, trades = run_external_backtest(
            features,
            signals,
            blueprint_id=blueprint_id,
            param_overrides=overrides,
        )
        summary = summarize_trades(trades)
        audit = audit_trade_ledger(trades, result)
        row = {
            "scenario": name,
            "closed_trades": summary["closed_trades"],
            "pnl_pct": summary["pnl_pct"],
            "profit_factor": summary["profit_factor"],
            "win_rate": summary["win_rate"],
            "ledger_audit_status": audit["status"],
            "result_error": result.get("error") if isinstance(result, dict) else None,
        }
        rows.append(row)
        if name == "base":
            base_closed_trades = int(summary["closed_trades"])
            if base_closed_trades <= 0:
                failures.append("base:NO_TRADES")
        if audit["status"] != "PASS":
            failures.append(f"{name}:LEDGER_AUDIT_FAILED")
        if name != "base" and base_closed_trades > 0 and summary["closed_trades"] <= 0:
            failures.append(f"{name}:NO_TRADES")
        if name != "base" and summary["closed_trades"] > 0 and summary["pnl_pct"] <= 0:
            failures.append(f"{name}:PNL_NOT_POSITIVE")

    scenario_count = max(len(rows) - 1, 0)
    positive_scenarios = sum(
        1 for row in rows if row["scenario"] != "base" and row["closed_trades"] > 0 and row["pnl_pct"] > 0
    )
    return {
        "status": "PASS" if not failures and scenario_count > 0 else "FAIL",
        "failures": failures,
        "scenario_count": scenario_count,
        "positive_scenarios": positive_scenarios,
        "rows": rows,
    }


def summarize_trades(trades: pd.DataFrame, initial_capital: float = 100.0) -> dict[str, Any]:
    if trades is None or trades.empty:
        return {
            "closed_trades": 0,
            "trade_events": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "pnl_pct": 0.0,
            "profit_factor": 0.0,
            "avg_holding_bars": 0.0,
            "exit_reasons": {},
        }
    frame = trades.copy()
    metric_frame = _closed_position_metrics(frame)
    wins = metric_frame[metric_frame["pnl"] > 0]
    losses = metric_frame[metric_frame["pnl"] < 0]
    gross_profit = float(wins["pnl"].sum()) if len(wins) else 0.0
    gross_loss = abs(float(losses["pnl"].sum())) if len(losses) else 0.0
    profit_factor = (
        float("inf")
        if gross_profit > 0 and gross_loss == 0
        else (gross_profit / gross_loss if gross_loss > 0 else 0.0)
    )
    hold_bars = 0.0
    if {"entry_time", "exit_time"}.issubset(metric_frame.columns):
        hold = (pd.to_datetime(metric_frame["exit_time"]) - pd.to_datetime(metric_frame["entry_time"])) / pd.Timedelta(hours=1)
        hold_bars = float(hold.clip(lower=0).mean()) if len(hold) else 0.0
    return {
        "closed_trades": int(len(metric_frame)),
        "trade_events": int(len(frame)),
        "wins": int(len(wins)),
        "losses": int(len(losses)),
        "win_rate": float(len(wins) / len(metric_frame) * 100.0) if len(metric_frame) else 0.0,
        "pnl_pct": float(frame["pnl"].sum() / initial_capital * 100.0),
        "profit_factor": profit_factor,
        "avg_holding_bars": hold_bars,
        "exit_reasons": frame["reason"].value_counts().to_dict() if "reason" in frame.columns else {},
    }


def _closed_position_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """Collapse partial and final close events into one position metric row.

    The optimized engine emits one event for a partial close and another for
    the eventual close.  Treating those rows independently can turn one
    winning position into two trades, or let a partial-only event fabricate a
    closed trade.  There is no public lifecycle id in older backtest ledgers,
    so use the strongest stable entry identity available and include symbol
    and side to avoid cross-market collisions.
    """

    if "reason" not in frame.columns or not frame["reason"].eq("PARTIAL").any():
        return frame

    group_columns: list[str]
    if "lifecycle_key" in frame.columns and frame["lifecycle_key"].notna().all():
        group_columns = ["lifecycle_key"]
    elif "position_id" in frame.columns and frame["position_id"].notna().all():
        group_columns = ["position_id"]
    elif "entry_bar_index" in frame.columns and frame["entry_bar_index"].notna().all():
        group_columns = [
            "entry_bar_index",
            *[column for column in ("symbol", "side", "entry_price") if column in frame.columns],
        ]
    else:
        group_columns = [column for column in ("entry_time", "signal_time", "symbol", "side", "entry_price") if column in frame.columns]

    if not group_columns:
        # A ledger without any entry identity cannot safely be aggregated.
        # Excluding PARTIAL rows still preserves the old fail-closed behavior.
        return frame.loc[frame["reason"] != "PARTIAL"].copy()

    rows: list[pd.Series] = []
    for _, group in frame.groupby(group_columns, dropna=False, sort=False):
        closed = group.loc[group["reason"] != "PARTIAL"]
        if closed.empty:
            continue
        row = closed.iloc[-1].copy()
        row["pnl"] = pd.to_numeric(group["pnl"], errors="coerce").sum()
        if "net_pnl" in group.columns:
            row["net_pnl"] = pd.to_numeric(group["net_pnl"], errors="coerce").sum()
        if "gross_pnl" in group.columns:
            row["gross_pnl"] = pd.to_numeric(group["gross_pnl"], errors="coerce").sum()
        if "entry_time" in group.columns:
            row["entry_time"] = pd.to_datetime(group["entry_time"], utc=True).min()
        if "exit_time" in group.columns:
            row["exit_time"] = pd.to_datetime(group["exit_time"], utc=True).max()
        rows.append(row)
    return pd.DataFrame(rows, columns=frame.columns) if rows else frame.iloc[0:0].copy()


def build_shifted_controls(signals: pd.Series, shifts: tuple[int, ...] = (1, 2, 4, 8)) -> dict[str, pd.Series]:
    controls: dict[str, pd.Series] = {}
    base = signals.dropna()
    positions = signals.index
    loc_map = {idx: pos for pos, idx in enumerate(positions)}
    for shift in shifts:
        shifted = pd.Series(index=signals.index, dtype=object)
        for idx, side in base.items():
            dest = loc_map.get(idx, -1) + shift
            if 0 <= dest < len(positions):
                shifted.iloc[dest] = side
        controls[f"shift_{shift}"] = shifted
    return controls


def build_random_controls(
    frame: pd.DataFrame,
    signals: pd.Series,
    runs: int = 30,
    seed: int = 42,
    blueprint_id: str = "session_range_reversion_limit",
) -> dict[str, pd.Series]:
    base = signals.dropna()
    if base.empty:
        return {}
    if blueprint_id == "volatility_compression_expansion":
        enriched = build_compression_frame(frame)
        eligible = enriched.index[
            enriched["recent_compression"].fillna(False)
            & ~enriched["compression_expansion_veto"].fillna(True)
        ]
    elif blueprint_id == "large_flow_breakout_trap_reversal_delayed":
        eligible = frame.index[
            frame.get("micro_large_flow_context_ready", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
            & frame.get("atr_regime_bucket", pd.Series("unknown", index=frame.index)).astype(str).ne("extreme")
        ]
    elif blueprint_id in {
        "premium_breakout_acceptance_downtrend_short",
        "premium_breakout_acceptance_downtrend_short_followthrough_1bar",
    }:
        basis = pd.to_numeric(frame.get("premium_basis_bps", pd.Series(np.nan, index=frame.index)), errors="coerce")
        basis_delta_4 = basis.diff(4)
        eligible = frame.index[
            frame.get("premium_available", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
            & frame.get("breakout_down_20", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
            & frame.get("trend_regime_bucket", pd.Series("", index=frame.index)).astype(str).eq("downtrend")
            & frame.get("atr_regime_bucket", pd.Series("unknown", index=frame.index)).astype(str).ne("extreme")
            & basis.lt(0)
            & basis_delta_4.lt(-0.5)
        ]
    elif blueprint_id == "sol_btc_eth_residual_mean_reversion":
        try:
            btc = load_historical_ohlcv("BTC", Path("data/historical"), timeframe="1h", index=True)
            eth = load_historical_ohlcv("ETH", Path("data/historical"), timeframe="1h", index=True)
            enriched = build_residual_frame(frame, btc, eth)
            eligible = enriched.index[
                enriched["residual_model_ready"].fillna(False)
                & enriched["residual_z"].abs().ge(1.5)
                & enriched["atr_regime_bucket"].astype(str).ne("extreme")
            ]
        except Exception:
            eligible = signals.index[:-2]
    else:
        enriched = build_session_range_frame(frame)
        eligible = enriched.index[
            enriched["session_range_regime_ok"].fillna(False)
            & ~enriched["session_range_veto"].fillna(True)
        ]
    eligible = eligible.intersection(signals.index[:-2])
    if len(eligible) == 0:
        eligible = signals.index[:-2]

    rng = np.random.default_rng(seed)
    controls: dict[str, pd.Series] = {}
    side_counts = base.value_counts().to_dict()
    for run in range(max(0, int(runs))):
        random_signal = pd.Series(index=signals.index, dtype=object)
        available = np.array(eligible, dtype=object)
        for side, count in side_counts.items():
            if len(available) == 0 or int(count) <= 0:
                continue
            size = min(int(count), len(available))
            chosen = rng.choice(available, size=size, replace=False)
            random_signal.loc[list(chosen)] = side
            chosen_values = set(chosen.tolist())
            available = np.asarray(
                [value for value in available.tolist() if value not in chosen_values],
                dtype=object,
            )
        controls[f"random_{run:03d}"] = random_signal
    return controls


def _pctl(values: list[float], pct: float) -> float:
    clean = [float(v) for v in values if np.isfinite(v)]
    return float(np.percentile(clean, pct)) if clean else 0.0


def evaluate_controls(
    features: pd.DataFrame,
    signals: pd.Series,
    random_runs: int = 30,
    blueprint_id: str = "session_range_reversion_limit",
) -> dict[str, Any]:
    shifted = build_shifted_controls(signals)
    randoms = build_random_controls(features, signals, runs=random_runs, blueprint_id=blueprint_id)
    rows: list[dict[str, Any]] = []
    for name, control_signal in {**shifted, **randoms}.items():
        result, trades = run_external_backtest(features, control_signal, blueprint_id=blueprint_id)
        summary = summarize_trades(trades)
        rows.append(
            {
                "name": name,
                "closed_trades": summary["closed_trades"],
                "pnl_pct": summary["pnl_pct"],
                "profit_factor": summary["profit_factor"],
                "result_error": result.get("error") if isinstance(result, dict) else None,
            }
        )
    pnl_values = [float(row["pnl_pct"]) for row in rows]
    pf_values = [float(row["profit_factor"]) for row in rows if np.isfinite(float(row["profit_factor"]))]
    return {
        "control_count": len(rows),
        "shifted_control_count": len(shifted),
        "random_control_count": len(randoms),
        "pnl_p50": _pctl(pnl_values, 50),
        "pnl_p90": _pctl(pnl_values, 90),
        "profit_factor_p50": _pctl(pf_values, 50),
        "profit_factor_p90": _pctl(pf_values, 90),
        "rows": rows[:20],
    }


def derive_validation_metrics(
    full_result: dict[str, Any],
    trades: pd.DataFrame,
    stress_result: dict[str, Any],
    stress_trades: pd.DataFrame,
    controls: dict[str, Any],
    *,
    holdout_ratio: float = 0.30,
    recent_days: int = 120,
    initial_capital: float = 100.0,
    as_of: pd.Timestamp | str | None = None,
) -> dict[str, Any]:
    if not isinstance(holdout_ratio, (int, float)) or isinstance(holdout_ratio, bool) or not 0.0 < float(holdout_ratio) < 1.0:
        raise ValueError("holdout_ratio must be between zero and one")
    if type(recent_days) is not int or recent_days <= 0:
        raise ValueError("recent_days must be a positive integer")
    if type(initial_capital) not in {int, float} or not np.isfinite(float(initial_capital)) or float(initial_capital) <= 0:
        raise ValueError("initial_capital must be positive and finite")
    full_pack = build_backtest_discipline_pack(trades, full_result, initial_capital=initial_capital)
    stress_pack = build_backtest_discipline_pack(stress_trades, stress_result, initial_capital=initial_capital)
    full_audit = full_pack["ledger_audit"]
    stress_audit = stress_pack["ledger_audit"]
    full = summarize_trades(trades)
    stress = summarize_trades(stress_trades)
    if trades is None or trades.empty:
        holdout = summarize_trades(pd.DataFrame())
        recent = summarize_trades(pd.DataFrame())
    else:
        frame = trades.copy()
        entry_time = pd.to_datetime(frame["entry_time"], utc=True)
        min_ts = entry_time.min()
        max_ts = entry_time.max()
        split_ts = min_ts + (max_ts - min_ts) * (1.0 - float(holdout_ratio))
        holdout = summarize_trades(frame.loc[entry_time >= split_ts])
        if as_of is None:
            effective_as_of = max_ts
        else:
            effective_as_of = pd.Timestamp(as_of)
            if effective_as_of.tzinfo is None:
                effective_as_of = effective_as_of.tz_localize("UTC")
            else:
                effective_as_of = effective_as_of.tz_convert("UTC")
            if effective_as_of < max_ts:
                raise ValueError("as_of cannot precede the latest trade")
        recent_cutoff = effective_as_of - pd.Timedelta(days=int(recent_days))
        recent = summarize_trades(frame.loc[entry_time >= recent_cutoff])

    control_lift = (
        type(controls.get("control_count")) is int
        and controls.get("control_count", 0) > 0
        and type(controls.get("shifted_control_count")) is int
        and controls.get("shifted_control_count", 0) > 0
        and type(controls.get("random_control_count")) is int
        and controls.get("random_control_count", 0) > 0
        and full["closed_trades"] >= 1
        and full["pnl_pct"] > float(controls.get("pnl_p90", 0.0))
        and full["profit_factor"] > float(controls.get("profit_factor_p50", 0.0))
    )

    return {
        "closed_trades": full["closed_trades"],
        "filled_trades": full["closed_trades"],
        "profit_factor": full["profit_factor"],
        "win_rate": full["win_rate"],
        "total_pnl_pct": full["pnl_pct"],
        "recent_120d_pnl_pct": recent["pnl_pct"],
        "holdout_pnl_pct": holdout["pnl_pct"],
        "stress_pnl_pct": stress["pnl_pct"],
        "shifted_random_control_lift": bool(control_lift),
        "max_drawdown_pct": float(full_result.get("max_drawdown", 999.0) or 999.0)
        if "error" not in full_result
        else 999.0,
        "avg_holding_bars": full["avg_holding_bars"],
        "exit_reasons": full["exit_reasons"],
        "backtest_ledger_audit_pass": full_audit["status"] == "PASS",
        "stress_backtest_ledger_audit_pass": stress_audit["status"] == "PASS",
        "walk_forward_pass": full_pack["walk_forward"]["status"] == "PASS",
        "monte_carlo_pass": full_pack["monte_carlo"]["status"] == "PASS",
        "backtest_ledger_audit": full_audit,
        "stress_backtest_ledger_audit": stress_audit,
        "backtest_discipline_pack": full_pack,
        "stress_backtest_discipline_pack": stress_pack,
    }


def validate_blueprint_execution(
    blueprint: dict[str, Any],
    features: pd.DataFrame,
    *,
    random_runs: int = 30,
    holdout_ratio: float = 0.30,
    data_dir: str | Path = "data/historical",
    diagnostics_report_path: str | Path = DEFAULT_DIAGNOSTICS_REPORT,
    mechanism_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    validation = validate_blueprint(blueprint)
    blueprint_id = str(blueprint.get("id", ""))
    if not validation.complete:
        return {
            "blueprint_id": blueprint_id,
            "status": "BLOCKED",
            "reason": validation.reason,
            "validation_metrics": None,
        }
    mechanism_gate = mechanism_gate_result(blueprint, diagnostics_report_path, mechanism_hashes)
    if not mechanism_gate["allowed"]:
        return {
            "blueprint_id": blueprint_id,
            "status": "BLOCKED",
            "reason": mechanism_gate["reason"],
            "mechanism_gate": mechanism_gate,
            "validation_metrics": None,
        }
    if blueprint_id not in SUPPORTED_BLUEPRINTS:
        return {
            "blueprint_id": blueprint_id,
            "status": "BLOCKED",
            "reason": "NO_EXECUTABLE_ADAPTER_FOR_BLUEPRINT",
            "mechanism_gate": mechanism_gate,
            "validation_metrics": None,
        }

    signals = generate_blueprint_signals(features, blueprint, data_dir=data_dir)
    full_result, trades = run_external_backtest(features, signals, blueprint_id=blueprint_id)
    stress_result, stress_trades = run_external_backtest(
        features,
        signals,
        stress=True,
        blueprint_id=blueprint_id,
    )
    controls = evaluate_controls(features, signals, random_runs=random_runs, blueprint_id=blueprint_id)
    metrics = derive_validation_metrics(
        full_result,
        trades,
        stress_result,
        stress_trades,
        controls,
        holdout_ratio=holdout_ratio,
        as_of=_ensure_index(features).index.max(),
    )
    scenario_matrix = evaluate_execution_scenario_matrix(
        features,
        signals,
        blueprint_id=blueprint_id,
    )
    metrics["scenario_stress_pass"] = scenario_matrix["status"] == "PASS"
    metrics["scenario_stress_matrix"] = scenario_matrix
    gate_result = evaluate_validation_gates(metrics)
    side_counts = signals.dropna().value_counts().to_dict()
    full_execution_params = backtest_params_for_blueprint(blueprint_id, stress=False)
    stress_execution_params = backtest_params_for_blueprint(blueprint_id, stress=True)

    return {
        "blueprint_id": blueprint_id,
        "status": "EVALUATED",
        "reason": "VALIDATION_METRICS_PRODUCED",
        "mechanism_gate": mechanism_gate,
        "signal_count": int(signals.notna().sum()),
        "side_counts": {str(k): int(v) for k, v in side_counts.items()},
        "validation_metrics": metrics,
        "gate_result": gate_result,
        "full_result": {k: v for k, v in full_result.items() if k != "trades"},
        "stress_result": {k: v for k, v in stress_result.items() if k != "trades"},
        "execution_model": {
            "standard": execution_model_snapshot(full_execution_params),
            "stress": execution_model_snapshot(stress_execution_params),
        },
        "controls": controls,
        "trade_sample": trades.head(20).to_dict(orient="records") if not trades.empty else [],
    }


def build_report(
    blueprint_id: str = "session_range_reversion_limit",
    symbol: str = "SOL",
    data_dir: str | Path = "data/historical",
    random_runs: int = 30,
    holdout_ratio: float = 0.30,
    diagnostics_report_path: str | Path = DEFAULT_DIAGNOSTICS_REPORT,
    mechanism_dir: str | Path = DEFAULT_MECHANISM_DIR,
) -> dict[str, Any]:
    blueprint_path = DEFAULT_BLUEPRINT_DIR / f"{blueprint_id}.json"
    blueprint = load_blueprint(blueprint_path)
    features = load_feature_frame(symbol, data_dir)
    mechanism_hashes = active_mechanism_hashes(load_mechanisms(mechanism_dir))
    execution = validate_blueprint_execution(
        blueprint,
        features,
        random_runs=random_runs,
        holdout_ratio=holdout_ratio,
        data_dir=data_dir,
        diagnostics_report_path=diagnostics_report_path,
        mechanism_hashes=mechanism_hashes,
    )
    return {
        "schema_version": "strategy_blueprint_validation_v1",
        "report": "SOL_STRATEGY_BLUEPRINT_VALIDATION",
        "generated_at_utc": utc_run_id("strategy_blueprint_validation", symbol, "1h"),
        "symbol": symbol.upper(),
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "optimizer_scope": False,
        "blueprint": {
            "id": blueprint.get("id"),
            "name": blueprint.get("name"),
            "source_path": blueprint.get("_source_path"),
            "mechanism_id": blueprint.get("mechanism_id"),
            "mechanism_sha256": blueprint.get("mechanism_sha256"),
        },
        "diagnostics_report_path": str(diagnostics_report_path),
        "mechanism_dir": str(mechanism_dir),
        "standard_validation_gates": STANDARD_VALIDATION_GATES,
        "execution": execution,
    }


def print_summary(report: dict[str, Any]) -> None:
    execution = report.get("execution", {})
    metrics = execution.get("validation_metrics") or {}
    gate = execution.get("gate_result") or {}
    print(
        f"{report['report']} | {report['symbol']} | "
        f"{execution.get('blueprint_id')} | signals={execution.get('signal_count', 0)}"
    )
    print(
        "  "
        f"trades={metrics.get('closed_trades', 0)} "
        f"pf={float(metrics.get('profit_factor', 0.0) or 0.0):.2f} "
        f"pnl={float(metrics.get('total_pnl_pct', 0.0) or 0.0):+.2f}% "
        f"holdout={float(metrics.get('holdout_pnl_pct', 0.0) or 0.0):+.2f}% "
        f"stress={float(metrics.get('stress_pnl_pct', 0.0) or 0.0):+.2f}%"
    )
    print(f"  decision={gate.get('decision')} | reason={gate.get('reason')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate one strategy blueprint through the 1h backtest contract")
    parser.add_argument("--blueprint", default="session_range_reversion_limit")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--random-runs", type=int, default=30)
    parser.add_argument("--holdout-ratio", type=float, default=0.30)
    parser.add_argument("--diagnostics-report", default=str(DEFAULT_DIAGNOSTICS_REPORT))
    parser.add_argument("--mechanism-dir", default=str(DEFAULT_MECHANISM_DIR))
    parser.add_argument("--save", default="")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(
        blueprint_id=args.blueprint,
        symbol=args.symbol,
        data_dir=args.data_dir,
        random_runs=args.random_runs,
        holdout_ratio=args.holdout_ratio,
        diagnostics_report_path=args.diagnostics_report,
        mechanism_dir=args.mechanism_dir,
    )
    save_path = (
        Path(args.save)
        if args.save
        else DEFAULT_REPORT_DIR / f"{args.blueprint}_validation_report.json"
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("strategy_blueprint_validation", args.symbol, "1h"),
            run_type="strategy_blueprint_validation",
            symbol=args.symbol,
            timeframe="1h",
            data_dir=Path(args.data_dir),
            script="analysis/strategy_factory/validation_harness.py",
            params={
                "blueprint": args.blueprint,
                "random_runs": args.random_runs,
                "holdout_ratio": args.holdout_ratio,
                "diagnostics_report": args.diagnostics_report,
                "mechanism_dir": args.mechanism_dir,
                "research_only": True,
            },
            result={
                "blueprint_id": report["execution"].get("blueprint_id"),
                "gate_result": report["execution"].get("gate_result"),
                "validation_metrics": report["execution"].get("validation_metrics"),
            },
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
