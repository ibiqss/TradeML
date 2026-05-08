# -*- coding: utf-8 -*-
"""Task-based indicator selection lab for SOL 15m research.

Indicators are evaluated by job: market type, direction, volatility, trigger,
flow confirmation, external context, and exit profile. Nothing here promotes a
strategy or writes live configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evidence_ledger import utc_run_id, write_manifest  # noqa: E402
from analysis.feature_layer import build_feature_frame, build_feature_readiness_report  # noqa: E402
from analysis.hypothesis_lab import BASELINE_EXIT_PARAMS, RESEARCH_RISK_PER_TRADE, summarize_result  # noqa: E402
from analysis.scoring import build_pipeline_backtest  # noqa: E402
from data.historical_loader import load_historical_ohlcv  # noqa: E402
from ml.indicator_signals import signal_fvg, signal_hull_cross, signal_liquidity_sweep, signal_msb  # noqa: E402
from strategy.indicators import calc_adx  # noqa: E402


MARKET_TYPES = {"trend_up", "trend_down", "range", "squeeze", "volatile_expansion", "chaos_no_trade"}
VOLATILITY_BUCKETS = {"low", "normal", "high", "extreme"}


@dataclass(frozen=True)
class TaskIndicatorSpec:
    name: str
    trigger: str
    direction_mode: str
    setup_type: str
    flow_mode: str
    allowed_market_types: tuple[str, ...]
    exit_profiles: tuple[str, ...] = ("baseline", "fast_escape", "trend_runner", "mean_revert_snap")


TASK_SPECS = [
    TaskIndicatorSpec(
        "vwap_reclaim_reject",
        "vwap_reclaim_reject",
        "both",
        "continuation",
        "continuation",
        ("trend_up", "trend_down", "range", "volatile_expansion"),
    ),
    TaskIndicatorSpec(
        "trend_pullback_reaction",
        "trend_pullback_reaction",
        "both",
        "continuation",
        "continuation",
        ("trend_up", "trend_down"),
    ),
    TaskIndicatorSpec(
        "breakout_structure_retest",
        "breakout_structure_retest",
        "both",
        "continuation",
        "continuation",
        ("trend_up", "trend_down", "volatile_expansion"),
    ),
    TaskIndicatorSpec(
        "fvg_retest_reaction",
        "fvg_retest_reaction",
        "both",
        "reversal",
        "reversal",
        ("trend_up", "trend_down", "range"),
    ),
    TaskIndicatorSpec(
        "liquidity_sweep_reversal",
        "liquidity_sweep_reversal",
        "both",
        "reversal",
        "reversal",
        ("range", "trend_up", "trend_down", "volatile_expansion"),
    ),
    TaskIndicatorSpec(
        "hull_cross_timing",
        "hull_cross_timing",
        "both",
        "timing",
        "continuation",
        ("trend_up", "trend_down", "volatile_expansion"),
    ),
]

EXIT_PROFILES: dict[str, dict[str, Any]] = {
    "baseline": dict(BASELINE_EXIT_PARAMS),
    "fast_escape": {
        **BASELINE_EXIT_PARAMS,
        "hard_stop_loss_atr": 2.2,
        "tp_atr_mult": 2.8,
        "max_bars": 24,
        "stale_timeout_bars": 12,
        "stale_min_profit": 0.0025,
    },
    "trend_runner": {
        **BASELINE_EXIT_PARAMS,
        "hard_stop_loss_atr": 3.2,
        "tp_atr_mult": 6.0,
        "trailing_activation_atr": 2.4,
        "trailing_step_atr": 1.1,
        "max_bars": 72,
    },
    "mean_revert_snap": {
        **BASELINE_EXIT_PARAMS,
        "hard_stop_loss_atr": 2.0,
        "tp_atr_mult": 2.2,
        "max_bars": 18,
        "stale_timeout_bars": 8,
        "stale_min_profit": 0.0015,
    },
}

TASK_LAYERS: dict[str, dict[str, Any]] = {
    "market_type_classifier": {
        "labels": sorted(MARKET_TYPES),
        "sources": ["EMA50/EMA200", "VWAP", "ATR rank", "range expansion", "RVOL", "ADX", "Choppiness"],
    },
    "direction_filter": {
        "sources": ["trend direction", "VWAP side/reclaim", "structure break direction"],
    },
    "volatility_adaptor": {
        "labels": ["low", "normal", "high", "extreme"],
        "default_veto": "extreme",
    },
    "trigger_setup": {
        "candidates": [spec.trigger for spec in TASK_SPECS],
    },
    "flow_guardian": {
        "continuation": ["participation", "delta alignment", "close location", "adverse CVD veto", "absorption veto"],
        "reversal": ["absorption", "close recovery/rejection"],
    },
    "external_sentinel": {
        "sources": ["BTC trend", "ETH trend", "BTC volatility", "SOL/BTC relative strength", "rolling BTC correlation"],
        "mode": "hard_veto_only",
    },
    "exit_strategist": {
        "profiles": list(EXIT_PROFILES),
    },
}


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.where(denominator != 0)


def _empty_signals(index: pd.Index) -> pd.Series:
    return pd.Series(np.nan, index=index, dtype=object)


def _combine_signals(long_mask: pd.Series, short_mask: pd.Series, index: pd.Index) -> pd.Series:
    signals = _empty_signals(index)
    signals.loc[long_mask.fillna(False)] = "LONG"
    signals.loc[short_mask.fillna(False)] = "SHORT"
    both = long_mask.fillna(False) & short_mask.fillna(False)
    signals.loc[both] = np.nan
    return signals


def _choppiness_index(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    atr_sum = tr.rolling(period, min_periods=period).sum()
    hl_range = (high.rolling(period, min_periods=period).max() - low.rolling(period, min_periods=period).min()).replace(0, np.nan)
    return (100.0 * np.log10(atr_sum / hl_range) / np.log10(period)).clip(0, 100)


def classify_volatility_bucket(atr_rank: float | int | None) -> str:
    if atr_rank is None or not np.isfinite(float(atr_rank)):
        return "normal"
    value = float(atr_rank)
    if value < 0.25:
        return "low"
    if value < 0.70:
        return "normal"
    if value < 0.90:
        return "high"
    return "extreme"


def classify_market_type(row: pd.Series) -> str:
    atr_rank = float(row.get("atr_pct_rank_200", np.nan))
    range_expansion = float(row.get("range_expansion_ratio", np.nan))
    rvol = float(row.get("rvol_20", np.nan))
    chop = float(row.get("choppiness_14", np.nan))
    adx = float(row.get("adx_14", np.nan))
    trend = str(row.get("trend_regime_bucket", "range"))
    squeeze = atr_rank < 0.25 and rvol < 0.90 and range_expansion < 0.90
    volatile_expansion = atr_rank >= 0.70 and (range_expansion >= 1.20 or rvol >= 1.20)
    chaos = atr_rank >= 0.90 and range_expansion >= 1.80

    if not np.isfinite(atr_rank):
        return "range"
    if chaos:
        return "chaos_no_trade"
    if squeeze:
        return "squeeze"
    if trend == "uptrend" and (adx >= 18.0 or chop < 55.0):
        return "trend_up"
    if trend == "downtrend" and (adx >= 18.0 or chop < 55.0):
        return "trend_down"
    if volatile_expansion:
        return "volatile_expansion"
    return "range"


def _reference_context(base: pd.DataFrame, references: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = base.copy()
    sol_ret = out["close"].pct_change()
    for name, ref in references.items():
        key = name.lower()
        aligned = ref.copy()
        if "timestamp" in aligned.columns:
            aligned["timestamp"] = pd.to_datetime(aligned["timestamp"], errors="coerce")
            aligned = aligned.set_index("timestamp")
        aligned = aligned.sort_index()
        joined = out[["close"]].join(aligned[["close"]].rename(columns={"close": f"{key}_close"}), how="left").ffill()
        ref_close = joined[f"{key}_close"]
        ref_ret = ref_close.pct_change()
        ref_ema50 = ref_close.ewm(span=50, adjust=False, min_periods=50).mean()
        ref_ema200 = ref_close.ewm(span=200, adjust=False, min_periods=200).mean()
        out[f"{key}_trend"] = np.where(ref_close > ref_ema200, "up", np.where(ref_close < ref_ema200, "down", "range"))
        out[f"{key}_vol_rank"] = ref_ret.abs().rolling(200, min_periods=50).rank(pct=True)
        out[f"corr_{key}_96"] = sol_ret.rolling(96, min_periods=32).corr(ref_ret)
        out[f"sol_vs_{key}_rs_96"] = sol_ret.rolling(96, min_periods=32).sum() - ref_ret.rolling(96, min_periods=32).sum()
    return out


def build_task_indicator_frame(sol_df: pd.DataFrame, references: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    features = build_feature_frame(sol_df)
    adx, _, _ = calc_adx(features["high"], features["low"], features["close"], 14)
    features["adx_14"] = adx
    features["choppiness_14"] = _choppiness_index(features["high"], features["low"], features["close"], 14)
    features["volatility_bucket"] = features["atr_pct_rank_200"].apply(classify_volatility_bucket)
    features["market_type"] = features.apply(classify_market_type, axis=1)
    references = references or {}
    if references:
        features = _reference_context(features, references)
    else:
        features["btc_trend"] = "range"
        features["eth_trend"] = "range"
        features["btc_vol_rank"] = np.nan
        features["eth_vol_rank"] = np.nan
        features["corr_btc_96"] = np.nan
        features["corr_eth_96"] = np.nan
        features["sol_vs_btc_rs_96"] = np.nan
        features["sol_vs_eth_rs_96"] = np.nan
    return features


def _raw_trigger_signals(features: pd.DataFrame, spec: TaskIndicatorSpec) -> pd.Series:
    idx = features.index
    if spec.trigger == "vwap_reclaim_reject":
        long_mask = (features["close"] > features["vwap_96"]) & (features["close"].shift(1) <= features["vwap_96"].shift(1)) & (features["close"] > features["open"])
        short_mask = (features["close"] < features["vwap_96"]) & (features["close"].shift(1) >= features["vwap_96"].shift(1)) & (features["close"] < features["open"])
        return _combine_signals(long_mask, short_mask, idx)
    if spec.trigger == "trend_pullback_reaction":
        long_mask = (
            (features["trend_regime_bucket"] == "uptrend")
            & (features["low"] <= features["ema_50"] * 1.004)
            & (features["close"] > features["open"])
            & (features["close_location_pct"] >= 0.55)
        )
        short_mask = (
            (features["trend_regime_bucket"] == "downtrend")
            & (features["high"] >= features["ema_50"] * 0.996)
            & (features["close"] < features["open"])
            & (features["close_location_pct"] <= 0.45)
        )
        return _combine_signals(long_mask, short_mask, idx)
    if spec.trigger == "breakout_structure_retest":
        long_msb, short_msb = signal_msb(features["high"], features["low"], features["close"], period=20)
        long_mask = (features["breakout_up_20"] | long_msb) & (features["close_location_pct"] >= 0.60)
        short_mask = (features["breakout_down_20"] | short_msb) & (features["close_location_pct"] <= 0.40)
        return _combine_signals(long_mask, short_mask, idx)
    if spec.trigger == "fvg_retest_reaction":
        long_mask, short_mask = signal_fvg(features["open"], features["high"], features["low"], features["close"], period=16)
        return _combine_signals(long_mask, short_mask, idx)
    if spec.trigger == "liquidity_sweep_reversal":
        long_mask, short_mask = signal_liquidity_sweep(features["high"], features["low"], features["close"], features["open"], period=20)
        return _combine_signals(long_mask, short_mask, idx)
    if spec.trigger == "hull_cross_timing":
        long_mask, short_mask = signal_hull_cross(features["close"], fast=9, slow=21)
        return _combine_signals(long_mask, short_mask, idx)
    raise ValueError(f"Unknown task trigger: {spec.trigger}")


def _apply_market_type(signals: pd.Series, features: pd.DataFrame, spec: TaskIndicatorSpec) -> pd.Series:
    allowed = features["market_type"].isin(spec.allowed_market_types)
    out = signals.copy()
    out.loc[~allowed] = np.nan
    return out


def _apply_direction_filter(signals: pd.Series, features: pd.DataFrame) -> pd.Series:
    long_ok = features["market_type"].isin(["trend_up", "range", "volatile_expansion"]) & (features["price_vs_vwap_96_pct"] > -1.25)
    short_ok = features["market_type"].isin(["trend_down", "range", "volatile_expansion"]) & (features["price_vs_vwap_96_pct"] < 1.25)
    out = signals.copy()
    out.loc[(out == "LONG") & ~long_ok] = np.nan
    out.loc[(out == "SHORT") & ~short_ok] = np.nan
    return out


def _apply_volatility_adaptor(signals: pd.Series, features: pd.DataFrame) -> pd.Series:
    out = signals.copy()
    out.loc[features["volatility_bucket"] == "extreme"] = np.nan
    return out


def _apply_flow_guardian(signals: pd.Series, features: pd.DataFrame, spec: TaskIndicatorSpec) -> pd.Series:
    out = signals.copy()
    continuation_long = (
        (features["participation_score"] >= 1.05)
        & (features["delta_ratio"] >= 0.06)
        & (features["close_location_pct"] >= 0.55)
        & ~features["bearish_cvd_divergence"]
        & (features["buy_absorption_score"] < 1.50)
    )
    continuation_short = (
        (features["participation_score"] >= 1.05)
        & (features["delta_ratio"] <= -0.06)
        & (features["close_location_pct"] <= 0.45)
        & ~features["bullish_cvd_divergence"]
        & (features["sell_absorption_score"] < 1.50)
    )
    reversal_long = (
        (features["sell_absorption_score"] >= 0.35)
        & (features["close_location_pct"] >= 0.55)
        & (features["delta_ratio"] > -0.35)
    )
    reversal_short = (
        (features["buy_absorption_score"] >= 0.35)
        & (features["close_location_pct"] <= 0.45)
        & (features["delta_ratio"] < 0.35)
    )
    if spec.flow_mode == "reversal":
        long_ok, short_ok = reversal_long, reversal_short
    else:
        long_ok, short_ok = continuation_long, continuation_short
    out.loc[(out == "LONG") & ~long_ok] = np.nan
    out.loc[(out == "SHORT") & ~short_ok] = np.nan
    return out


def _apply_external_sentinel(signals: pd.Series, features: pd.DataFrame) -> pd.Series:
    out = signals.copy()
    btc_trend = features.get("btc_trend", pd.Series("range", index=features.index)).fillna("range")
    eth_trend = features.get("eth_trend", pd.Series("range", index=features.index)).fillna("range")
    btc_vol = features.get("btc_vol_rank", pd.Series(np.nan, index=features.index)).fillna(0.5)
    sol_vs_btc = features.get("sol_vs_btc_rs_96", pd.Series(0.0, index=features.index)).fillna(0.0)
    corr_btc = features.get("corr_btc_96", pd.Series(0.0, index=features.index)).fillna(0.0)

    systemic_risk = btc_vol >= 0.95
    long_veto = systemic_risk | ((btc_trend == "down") & (eth_trend == "down") & (corr_btc > 0.35)) | ((sol_vs_btc < -0.04) & (btc_trend == "down"))
    short_veto = systemic_risk | ((btc_trend == "up") & (eth_trend == "up") & (corr_btc > 0.35)) | ((sol_vs_btc > 0.04) & (btc_trend == "up"))
    out.loc[(out == "LONG") & long_veto] = np.nan
    out.loc[(out == "SHORT") & short_veto] = np.nan
    return out


def generate_task_signals(features: pd.DataFrame, spec: TaskIndicatorSpec, stage: str = "S5") -> pd.Series:
    signals = _raw_trigger_signals(features, spec)
    if stage == "S0":
        return signals
    signals = _apply_market_type(signals, features, spec)
    if stage == "S1":
        return signals
    signals = _apply_direction_filter(signals, features)
    if stage == "S2":
        return signals
    signals = _apply_volatility_adaptor(signals, features)
    if stage == "S3":
        return signals
    signals = _apply_flow_guardian(signals, features, spec)
    if stage == "S4":
        return signals
    signals = _apply_external_sentinel(signals, features)
    if stage == "S5":
        return signals
    raise ValueError(f"Unknown ablation stage: {stage}")


def _signals_count(signals: pd.Series) -> dict[str, int]:
    return {
        "long": int((signals == "LONG").sum()),
        "short": int((signals == "SHORT").sum()),
        "total": int(signals.notna().sum()),
    }


def _run_backtest(df: pd.DataFrame, signals: pd.Series, exit_params: dict[str, Any]) -> dict[str, Any]:
    signals_dict = {ts: sig for ts, sig in signals.dropna().items() if isinstance(sig, str) and sig in {"LONG", "SHORT"}}
    if len(signals_dict) < 3:
        return {"error": "not_enough_signals", "signal_count": len(signals_dict)}
    bt = build_pipeline_backtest(exit_params, risk_per_trade=RESEARCH_RISK_PER_TRADE)
    bt._external_signals = signals_dict
    result = bt.run(df)
    if result is None:
        return {"error": "backtest_none", "signal_count": len(signals_dict)}
    if isinstance(result, dict) and "error" in result:
        return {"error": result["error"], "signal_count": len(signals_dict)}
    return result


def _summarize(df: pd.DataFrame, features: pd.DataFrame, signals: pd.Series, exit_params: dict[str, Any]) -> dict[str, Any]:
    return summarize_result(_run_backtest(df, signals, exit_params), len(df), features)


def _numeric_pf(summary: dict[str, Any]) -> float:
    value = summary.get("profit_factor")
    if value in {None, "inf"}:
        return 0.0 if value is None else 999.0
    return float(value)


def _summary_metric(summary: dict[str, Any], key: str) -> float | None:
    if "error" in summary:
        return None
    value = summary.get(key)
    if value is None:
        return None
    if value == "inf":
        return 999.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _stage_effects(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    effects: list[dict[str, Any]] = []
    previous: dict[str, Any] | None = None
    for item in stages:
        if previous is None:
            previous = item
            continue
        summary = item["summary"]
        previous_summary = previous["summary"]
        pf = _summary_metric(summary, "profit_factor")
        previous_pf = _summary_metric(previous_summary, "profit_factor")
        pnl = _summary_metric(summary, "total_pnl_pct")
        previous_pnl = _summary_metric(previous_summary, "total_pnl_pct")
        win_rate = _summary_metric(summary, "win_rate")
        previous_win_rate = _summary_metric(previous_summary, "win_rate")
        effects.append(
            {
                "stage": item["stage"],
                "signals_removed": int(item["removed_vs_previous"] or 0),
                "profit_factor_delta": None if pf is None or previous_pf is None else round(pf - previous_pf, 4),
                "pnl_delta": None if pnl is None or previous_pnl is None else round(pnl - previous_pnl, 4),
                "win_rate_delta": None if win_rate is None or previous_win_rate is None else round(win_rate - previous_win_rate, 4),
                "improved_profit_factor": None if pf is None or previous_pf is None else bool(pf > previous_pf),
                "improved_pnl": None if pnl is None or previous_pnl is None else bool(pnl > previous_pnl),
            }
        )
        previous = item
    return effects


def _window_results(df: pd.DataFrame, features: pd.DataFrame, signals: pd.Series, windows: int, exit_params: dict[str, Any]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    if windows <= 1:
        return results
    for idx, window_index in enumerate(np.array_split(df.index, windows)):
        window_df = df.loc[window_index]
        if window_df.empty:
            continue
        summary = _summarize(window_df, features.loc[window_df.index], signals.loc[window_df.index], exit_params)
        results.append({"window": idx + 1, "start": str(window_df.index[0]), "end": str(window_df.index[-1]), **summary})
    return results


def _classify(full: dict[str, Any], windows: list[dict[str, Any]]) -> str:
    if "error" in full:
        return "REJECT"
    trades = int(full.get("total_trades", 0))
    pf = _numeric_pf(full)
    pnl = float(full.get("total_pnl_pct", 0.0))
    dd = float(full.get("max_drawdown", 999.0))
    pf_ok = sum(1 for item in windows if "error" not in item and _numeric_pf(item) >= 1.0)
    if 50 <= trades <= 700 and pf >= 1.18 and pnl > 0 and dd <= 22.0 and pf_ok >= 4:
        return "CANDIDATE_SEED"
    if 25 <= trades <= 900 and pf >= 1.02 and dd <= 30.0 and pf_ok >= 3:
        return "RESEARCH_MORE"
    return "REJECT"


def evaluate_spec(df: pd.DataFrame, features: pd.DataFrame, spec: TaskIndicatorSpec, windows: int) -> dict[str, Any]:
    stages: list[dict[str, Any]] = []
    previous_count: int | None = None
    for stage in ["S0", "S1", "S2", "S3", "S4", "S5"]:
        signals = generate_task_signals(features, spec, stage=stage)
        counts = _signals_count(signals)
        summary = _summarize(df, features, signals, EXIT_PROFILES["baseline"])
        stages.append(
            {
                "stage": stage,
                "signals": counts,
                "removed_vs_previous": None if previous_count is None else int(previous_count - counts["total"]),
                "summary": summary,
            }
        )
        previous_count = counts["total"]

    final_signals = generate_task_signals(features, spec, stage="S5")
    exit_profiles: list[dict[str, Any]] = []
    final_signal_counts = _signals_count(final_signals)
    for profile_name in spec.exit_profiles:
        summary = _summarize(df, features, final_signals, EXIT_PROFILES[profile_name])
        exit_profiles.append({"profile": profile_name, "signals": final_signal_counts, "summary": summary})

    best_profile = max(
        exit_profiles,
        key=lambda item: (
            float(item["summary"].get("score", -999.0)),
            float(item["summary"].get("total_pnl_pct", -999.0)) if "error" not in item["summary"] else -999.0,
        ),
    )
    windows_result = _window_results(df, features, final_signals, windows, EXIT_PROFILES[str(best_profile["profile"])])
    decision = _classify(best_profile["summary"], windows_result)
    return {
        "name": spec.name,
        "trigger": spec.trigger,
        "setup_type": spec.setup_type,
        "flow_mode": spec.flow_mode,
        "allowed_market_types": list(spec.allowed_market_types),
        "ablation": stages,
        "layer_effects": _stage_effects(stages),
        "final_signals": final_signal_counts,
        "exit_profiles": exit_profiles,
        "best_exit_profile": best_profile["profile"],
        "windows": windows_result,
        "decision": decision,
    }


def _load_references(data_dir: Path) -> dict[str, pd.DataFrame]:
    refs: dict[str, pd.DataFrame] = {}
    for symbol in ["BTC", "ETH"]:
        try:
            refs[symbol] = load_historical_ohlcv(symbol, data_dir, "15m", index=True)
        except FileNotFoundError:
            continue
    return refs


def summarize_task_report(report: dict[str, Any]) -> dict[str, Any]:
    ranked = report.get("ranking", [])
    best_name = ranked[0] if ranked else None
    best = next((item for item in report.get("hypotheses", []) if item.get("name") == best_name), None)
    best_profile = best.get("best_exit_profile") if isinstance(best, dict) else None
    best_summary = {}
    if isinstance(best, dict):
        best_summary = next((item["summary"] for item in best.get("exit_profiles", []) if item.get("profile") == best_profile), {})
    return {
        "report": report.get("report"),
        "ranking": ranked,
        "decision_counts": report.get("decision_counts", {}),
        "best_hypothesis": best_name,
        "best_exit_profile": best_profile,
        "best_decision": best.get("decision") if isinstance(best, dict) else None,
        "best_total_trades": best_summary.get("total_trades"),
        "best_profit_factor": best_summary.get("profit_factor"),
        "best_total_pnl_pct": best_summary.get("total_pnl_pct"),
        "best_max_drawdown": best_summary.get("max_drawdown"),
    }


def build_report(symbol: str = "SOL", data_dir: str | Path = "data/historical", windows: int = 6) -> dict[str, Any]:
    data_dir = Path(data_dir)
    df = load_historical_ohlcv(symbol, data_dir, "15m", index=True)
    refs = _load_references(data_dir)
    features = build_task_indicator_frame(df, refs)
    results = [evaluate_spec(df, features, spec, max(1, int(windows))) for spec in TASK_SPECS]
    ranked_results = sorted(
        results,
        key=lambda item: (
            {"CANDIDATE_SEED": 2, "RESEARCH_MORE": 1, "REJECT": 0}.get(str(item["decision"]), 0),
            max(float(profile["summary"].get("score", -999.0)) for profile in item["exit_profiles"]),
        ),
        reverse=True,
    )
    return {
        "schema_version": "task_indicator_lab_v1",
        "report": "SOL_TASK_INDICATOR_LAB_V1",
        "generated_at_utc": utc_run_id("task_indicator_lab_report", symbol),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "data": {"start": str(df.index[0]), "end": str(df.index[-1]), "bars": int(len(df))},
        "references": sorted(refs.keys()),
        "feature_readiness": build_feature_readiness_report(df),
        "backtest_contract": "analysis/backtest_contract.md",
        "method": "ablation",
        "task_layers": TASK_LAYERS,
        "stages": ["S0", "S1", "S2", "S3", "S4", "S5", "S6"],
        "exit_profiles": EXIT_PROFILES,
        "hypotheses": results,
        "ranking": [item["name"] for item in ranked_results],
        "decision_counts": {str(k): int(v) for k, v in pd.Series([item["decision"] for item in results]).value_counts().to_dict().items()},
        "playbook": [
            {
                "name": item["name"],
                "decision": item["decision"],
                "best_exit_profile": item["best_exit_profile"],
                "final_signals": item["final_signals"],
            }
            for item in ranked_results[:5]
        ],
    }


def print_summary(report: dict[str, Any]) -> None:
    print(f"{report['report']} | {report['symbol']} | {report['data']['start']} -> {report['data']['end']}")
    print(f"References: {report['references']}")
    print(f"Decisions: {report['decision_counts']}")
    print("Ranking: " + ", ".join(report["ranking"]))
    for name in report["ranking"]:
        item = next(row for row in report["hypotheses"] if row["name"] == name)
        profile_name = item["best_exit_profile"]
        summary = next(row["summary"] for row in item["exit_profiles"] if row["profile"] == profile_name)
        if "error" in summary:
            print(f"  {name}: {item['decision']} profile={profile_name} error={summary['error']} signals={item['final_signals']['total']}")
            continue
        print(
            f"  {name}: {item['decision']} profile={profile_name} trades={summary['total_trades']} "
            f"pnl={summary['total_pnl_pct']:+.2f}% pf={summary['profit_factor']} "
            f"dd={summary['max_drawdown']:.2f}% signals={item['final_signals']['total']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SOL task-based indicator selection lab")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--windows", type=int, default=6)
    parser.add_argument("--save", default="analysis/task_indicator_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(args.symbol, args.data_dir, windows=max(1, int(args.windows)))
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("task_indicator_lab", args.symbol, "15m"),
            run_type="task_indicator_lab",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/task_indicator_lab.py",
            params={"symbol": args.symbol.upper(), "windows": max(1, int(args.windows))},
            result=summarize_task_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
