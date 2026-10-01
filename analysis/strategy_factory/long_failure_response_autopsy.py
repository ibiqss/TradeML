# -*- coding: utf-8 -*-
"""Post-entry response autopsy for the frozen LONG signal set.

This report searches for observable closed-bar evidence that separates an
outright no-recovery failure from a late winner.  H24/H48 path labels are used
only after the fact for attribution; all tested conditions use information
available at the checkpoint.  No strategy or shadow artifact is generated.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.loss_recovery_horizon_analysis import _prepare  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, replay_events  # noqa: E402


ENTRY_LATENCY = 2
BASELINE_HORIZON = 48
OUTCOMES = ("fast_win", "late_win", "giveback", "failure")

# These are the actual frozen setup conditions used by _prepare.  They are
# copied here only to explain what an already-selected signal passed and to
# measure when those conditions subsequently deteriorated.  They are not a
# new entry rule.
LONG_COMPONENT_NAMES = (
    "range_position48_ge_0.60",
    "return24_ge_0",
    "close_above_ema24",
    "flow_delta_ge_0.02",
    "rvol20_ge_1",
    "peer_return24_ge_0",
    "slope24_ge_0.005",
)
SHORT_COMPONENT_NAMES = (
    "range_position48_le_0.40",
    "return24_le_0",
    "close_below_ema24",
    "flow_delta_le_-0.05",
    "rvol20_ge_1.20",
    "compression96_le_1",
    "efficiency96_ge_0.10",
    "shock_ratio_ge_1",
    "atr_rank240_le_0.65",
    "peer_return24_le_0",
)


def _key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (str(row.get("symbol", "")), str(row.get("signal_time", "")), str(row.get("entry_time", "")))


def _label(h24: float, h48: float) -> str:
    if h24 > 0 and h48 > 0:
        return "fast_win"
    if h24 <= 0 and h48 > 0:
        return "late_win"
    if h24 > 0 and h48 <= 0:
        return "giveback"
    return "failure"


def _profile():
    from analysis.pipeline_contracts import ExecutionProfile

    return ExecutionProfile(
        profile_id="long_failure_response_autopsy_10x_v1",
        timeframe="1h",
        horizon_bars=BASELINE_HORIZON,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=ENTRY_LATENCY,
    )


def _finite(value: Any) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _component_state(frame: pd.DataFrame, index: int) -> dict[str, Any]:
    """Evaluate long/short setup components on one closed candle."""

    row = frame.iloc[index]
    def value(name: str) -> float | None:
        return _finite(row.get(name))

    ema = value("ema24")
    prior_ema = _finite(frame.iloc[max(0, index - 12)].get("ema24"))
    slope = (ema / prior_ema - 1.0) if ema is not None and prior_ema not in (None, 0.0) else None
    long_flags = (
        value("range_position48") is not None and value("range_position48") >= 0.60,
        value("return24") is not None and value("return24") >= 0.0,
        value("close") is not None and ema is not None and value("close") > ema,
        value("flow_delta") is not None and value("flow_delta") >= 0.02,
        value("rvol20") is not None and value("rvol20") >= 1.0,
        value("peer_basket_return_24") is not None and value("peer_basket_return_24") >= 0.0,
        slope is not None and slope >= 0.005,
    )
    short_flags = (
        value("range_position48") is not None and value("range_position48") <= 0.40,
        value("return24") is not None and value("return24") <= 0.0,
        value("close") is not None and ema is not None and value("close") < ema,
        value("flow_delta") is not None and value("flow_delta") <= -0.05,
        value("rvol20") is not None and value("rvol20") >= 1.20,
        value("compression_ratio96") is not None and value("compression_ratio96") <= 1.0,
        value("efficiency_96") is not None and value("efficiency_96") >= 0.10,
        value("shock_ratio") is not None and value("shock_ratio") >= 1.0,
        value("atr_rank_240") is not None and value("atr_rank_240") <= 0.65,
        value("peer_basket_return_24") is not None and value("peer_basket_return_24") <= 0.0,
    )
    return {
        "long_pass_count": int(sum(long_flags)),
        "long_failed_components": [name for name, passed in zip(LONG_COMPONENT_NAMES, long_flags) if not passed],
        "short_pass_count": int(sum(short_flags)),
        "short_passed_components": [name for name, passed in zip(SHORT_COMPONENT_NAMES, short_flags) if passed],
        "slope24": slope,
        "oi_pct_6": value("oi_pct_6"),
        "oi_pct_24": value("oi_pct_24"),
        "relative_strength_24": value("relative_strength_24"),
        "range_position48": value("range_position48"),
        "return24": value("return24"),
        "compression_ratio96": value("compression_ratio96"),
        "efficiency_96": value("efficiency_96"),
        "shock_ratio": value("shock_ratio"),
        "atr_rank_240": value("atr_rank_240"),
    }


def _signal_feature_snapshot(frame: pd.DataFrame, index: int) -> dict[str, Any]:
    """Keep the actual signal-candle values and distance from each threshold."""

    row = frame.iloc[index]
    def value(name: str) -> float | None:
        return _finite(row.get(name))

    ema = value("ema24")
    close = value("close")
    prior_ema = _finite(frame.iloc[max(0, index - 12)].get("ema24"))
    slope = (ema / prior_ema - 1.0) if ema is not None and prior_ema not in (None, 0.0) else None
    return {
        "range_position48": value("range_position48"),
        "return24": value("return24"),
        "close": close,
        "ema24": ema,
        "close_minus_ema_bps": ((close - ema) / close * 10000.0) if close is not None and ema not in (None, 0.0) else None,
        "flow_delta": value("flow_delta"),
        "large_delta_ratio_50k": value("large_delta_ratio_50k"),
        "rvol20": value("rvol20"),
        "peer_basket_return_24": value("peer_basket_return_24"),
        "slope24": slope,
        "oi_pct_6": value("oi_pct_6"),
        "oi_pct_24": value("oi_pct_24"),
        "relative_strength_24": value("relative_strength_24"),
        "shock_ratio": value("shock_ratio"),
        "compression_ratio96": value("compression_ratio96"),
        "efficiency_96": value("efficiency_96"),
        "atr_rank_240": value("atr_rank_240"),
    }


def _rows(scope_days: int) -> list[dict[str, Any]]:
    frames, eligible, *_ = _prepare(side="LONG", scope_days=scope_days)
    profile = _profile()
    by_horizon: dict[int, dict[tuple[str, str, str], dict[str, Any]]] = {}
    for horizon in (24, 48):
        replayed: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            frame.attrs["symbol"] = symbol
            replayed.extend(
                replay_events(
                    frame,
                    eligible[symbol],
                    side="LONG",
                    profile=profile,
                    exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                    latency_bars=ENTRY_LATENCY,
                    timeframe="1h",
                )
            )
        by_horizon[horizon] = {_key(row): row for row in replayed}

    records: list[dict[str, Any]] = []
    for key, row48 in by_horizon[48].items():
        row24 = by_horizon[24].get(key)
        if row24 is None:
            continue
        symbol = str(row48["symbol"])
        frame = frames[symbol]
        entry_index = int(row48["entry_index"])
        entry = _finite(row48.get("entry_price"))
        if entry is None or entry <= 0:
            continue
        path = _label(float(row24.get("net_return_bps", 0.0)), float(row48.get("net_return_bps", 0.0)))
        signal_index = int(row48["signal_index"])
        signal_components = _component_state(frame, signal_index)
        signal_features = _signal_feature_snapshot(frame, signal_index)
        max_checkpoint = min(36, len(frame) - entry_index - 1)
        for checkpoint in (6, 12, 18, 24, 36):
            if checkpoint > max_checkpoint:
                continue
            index = entry_index + checkpoint - 1
            close = _finite(frame.iloc[index].get("close"))
            high = _finite(frame.iloc[index].get("high"))
            low = _finite(frame.iloc[index].get("low"))
            ema = _finite(frame.iloc[index].get("ema24"))
            flow = _finite(frame.iloc[index].get("flow_delta"))
            large = _finite(frame.iloc[index].get("large_delta_ratio_50k"))
            if close is None or high is None or low is None:
                continue
            window = frame.iloc[entry_index : index + 1]
            lows = pd.to_numeric(window["low"], errors="coerce")
            highs = pd.to_numeric(window["high"], errors="coerce")
            mae = float((lows.min() - entry) / entry * 10000.0) if not lows.dropna().empty else None
            mfe = float((highs.max() - entry) / entry * 10000.0) if not highs.dropna().empty else None
            close_return = float((close - entry) / entry * 10000.0)
            close_ema = float((close - ema) / entry * 10000.0) if ema is not None else None
            components = _component_state(frame, index)
            records.append(
                {
                    "key": key,
                    "symbol": symbol,
                    "signal_time": row48["signal_time"],
                    "checkpoint_bars": checkpoint,
                    "path_label": path,
                    "h48_net_return_bps": float(row48.get("net_return_bps", 0.0)),
                    "checkpoint_return_bps": close_return,
                    "checkpoint_mae_bps": mae,
                    "checkpoint_mfe_bps": mfe,
                    "close_vs_ema_bps": close_ema,
                    "flow_delta": flow,
                    "large_delta_ratio_50k": large,
                    **components,
                    "signal_long_pass_count": signal_components["long_pass_count"],
                    "signal_long_failed_components": signal_components["long_failed_components"],
                    "signal_features": signal_features,
                }
            )
    return records


def _condition_catalog() -> dict[str, Callable[[dict[str, Any]], bool]]:
    def le(field: str, threshold: float) -> Callable[[dict[str, Any]], bool]:
        return lambda row: (_finite(row.get(field)) is not None and float(row[field]) <= threshold)

    def lt(field: str, threshold: float) -> Callable[[dict[str, Any]], bool]:
        return lambda row: (_finite(row.get(field)) is not None and float(row[field]) < threshold)

    def and_(*predicates: Callable[[dict[str, Any]], bool]) -> Callable[[dict[str, Any]], bool]:
        return lambda row: all(predicate(row) for predicate in predicates)

    return {
        "return_le_0": le("checkpoint_return_bps", 0.0),
        "return_le_-100": le("checkpoint_return_bps", -100.0),
        "return_le_-300": le("checkpoint_return_bps", -300.0),
        "return_le_-400": le("checkpoint_return_bps", -400.0),
        "return_le_-500": le("checkpoint_return_bps", -500.0),
        "return_le_-300_and_ema_fail": and_(le("checkpoint_return_bps", -300.0), le("close_vs_ema_bps", 0.0)),
        "return_le_-300_and_flow_negative": and_(le("checkpoint_return_bps", -300.0), lt("flow_delta", 0.0)),
        "return_le_-300_and_both": and_(le("checkpoint_return_bps", -300.0), le("close_vs_ema_bps", 0.0), lt("flow_delta", 0.0)),
        "return_le_0_and_ema_fail": and_(le("checkpoint_return_bps", 0.0), le("close_vs_ema_bps", 0.0)),
        "return_le_0_and_flow_negative": and_(le("checkpoint_return_bps", 0.0), lt("flow_delta", 0.0)),
        "return_le_0_and_both": and_(le("checkpoint_return_bps", 0.0), le("close_vs_ema_bps", 0.0), lt("flow_delta", 0.0)),
        "return_le_0_flow_negative_large_negative": and_(le("checkpoint_return_bps", 0.0), lt("flow_delta", 0.0), lt("large_delta_ratio_50k", 0.0)),
        "return_le_0_flow_negative_rs_negative": and_(le("checkpoint_return_bps", 0.0), lt("flow_delta", 0.0), lt("relative_strength_24", 0.0)),
        "return_le_-100_and_flow_negative": and_(le("checkpoint_return_bps", -100.0), lt("flow_delta", 0.0)),
        "return_le_-100_and_ema_fail": and_(le("checkpoint_return_bps", -100.0), le("close_vs_ema_bps", 0.0)),
        "return_le_-100_ema_flow": and_(le("checkpoint_return_bps", -100.0), le("close_vs_ema_bps", 0.0), lt("flow_delta", 0.0)),
        "return_le_-100_ema_flow_rs": and_(le("checkpoint_return_bps", -100.0), le("close_vs_ema_bps", 0.0), lt("flow_delta", 0.0), lt("relative_strength_24", 0.0)),
        "return_le_-100_ema_flow_large": and_(le("checkpoint_return_bps", -100.0), le("close_vs_ema_bps", 0.0), lt("flow_delta", 0.0), lt("large_delta_ratio_50k", 0.0)),
        "mfe_le_0": le("checkpoint_mfe_bps", 0.0),
        "mae_le_-300": le("checkpoint_mae_bps", -300.0),
        "mae_le_-500": le("checkpoint_mae_bps", -500.0),
    }


def _summarize(rows: list[dict[str, Any]], predicate: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    selected = [row for row in rows if predicate(row)]
    counts = Counter(row["path_label"] for row in selected)
    totals = Counter(row["path_label"] for row in rows)
    return {
        "selected_count": len(selected),
        "selected_net_bps": float(sum(float(row["h48_net_return_bps"]) for row in selected)),
        "path_counts": {name: int(counts.get(name, 0)) for name in OUTCOMES},
        "failure_capture_pct": float(counts.get("failure", 0) / totals.get("failure", 1) * 100.0) if totals.get("failure", 0) else None,
        "late_winner_capture_pct": float(counts.get("late_win", 0) / totals.get("late_win", 1) * 100.0) if totals.get("late_win", 0) else None,
        "problem_capture_pct": float((counts.get("failure", 0) + counts.get("giveback", 0)) / (totals.get("failure", 0) + totals.get("giveback", 0)) * 100.0) if (totals.get("failure", 0) + totals.get("giveback", 0)) else None,
    }


def _transition_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    totals = Counter(row["path_label"] for row in rows)
    output: dict[str, Any] = {}
    for name in OUTCOMES:
        subset = [row for row in rows if row["path_label"] == name]
        count = len(subset)
        output[name] = {
            "count": count,
            "long_core_pass_count_mean": float(pd.Series([row["long_pass_count"] for row in subset]).mean()) if subset else None,
            "short_core_pass_count_mean": float(pd.Series([row["short_pass_count"] for row in subset]).mean()) if subset else None,
            "long_core_failed_pct": float(sum(row["long_pass_count"] < len(LONG_COMPONENT_NAMES) for row in subset) / count * 100.0) if count else None,
            "short_score_ge_6_pct": float(sum(row["short_pass_count"] >= 6 for row in subset) / count * 100.0) if count else None,
            "long_failed_and_short_score_ge_6_pct": float(sum(row["long_pass_count"] < len(LONG_COMPONENT_NAMES) and row["short_pass_count"] >= 6 for row in subset) / count * 100.0) if count else None,
        }
    output["all"] = {
        "count": len(rows),
        "path_counts": {name: int(totals.get(name, 0)) for name in OUTCOMES},
        "long_to_short_transition_definition": "long core loses at least one component and short score reaches >=6/10; descriptive only",
    }
    return output


def _path_feature_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Distribution of the post-entry drift, split by the eventual path."""

    numeric = (
        "checkpoint_return_bps",
        "checkpoint_mae_bps",
        "checkpoint_mfe_bps",
        "flow_delta",
        "large_delta_ratio_50k",
        "oi_pct_6",
        "relative_strength_24",
        "long_pass_count",
        "short_pass_count",
    )
    output: dict[str, Any] = {}
    for outcome in OUTCOMES:
        subset = [row for row in rows if row["path_label"] == outcome]
        item: dict[str, Any] = {"count": len(subset)}
        for field in numeric:
            values = pd.to_numeric(pd.Series([row.get(field) for row in subset]), errors="coerce").dropna()
            item[field] = {
                "p25": float(values.quantile(0.25)) if not values.empty else None,
                "p50": float(values.quantile(0.50)) if not values.empty else None,
                "p75": float(values.quantile(0.75)) if not values.empty else None,
                "mean": float(values.mean()) if not values.empty else None,
            }
        item["return_le_-300_pct"] = float(sum(float(row.get("checkpoint_return_bps", 0.0)) <= -300.0 for row in subset) / len(subset) * 100.0) if subset else None
        item["flow_negative_pct"] = float(sum((_finite(row.get("flow_delta")) is not None and float(row["flow_delta"]) < 0.0) for row in subset) / len(subset) * 100.0) if subset else None
        item["large_delta_negative_pct"] = float(sum((_finite(row.get("large_delta_ratio_50k")) is not None and float(row["large_delta_ratio_50k"]) < 0.0) for row in subset) / len(subset) * 100.0) if subset else None
        item["oi_contracting_pct"] = float(sum((_finite(row.get("oi_pct_6")) is not None and float(row["oi_pct_6"]) < 0.0) for row in subset) / len(subset) * 100.0) if subset else None
        item["short_score_ge_6_pct"] = float(sum(int(row.get("short_pass_count", 0)) >= 6 for row in subset) / len(subset) * 100.0) if subset else None
        output[outcome] = item
    return output


def _failure_timelines(records: list[dict[str, Any]], limit: int = 25) -> list[dict[str, Any]]:
    failures = [row for row in records if row["path_label"] == "failure"]
    by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in failures:
        by_key.setdefault(row["key"], []).append(row)
    ranked = sorted(
        by_key.items(),
        key=lambda item: min(float(row["h48_net_return_bps"]) for row in item[1]),
    )[:limit]
    output: list[dict[str, Any]] = []
    for key, timeline in ranked:
        ordered = sorted(timeline, key=lambda row: int(row["checkpoint_bars"]))
        first = ordered[0]
        output.append(
            {
                "symbol": first["symbol"],
                "signal_time": first["signal_time"],
                "h48_net_return_bps": first["h48_net_return_bps"],
                "signal_long_pass_count": first["signal_long_pass_count"],
                "signal_long_failed_components": first["signal_long_failed_components"],
                "signal_features": first["signal_features"],
                "timeline": [
                    {
                        "bars": row["checkpoint_bars"],
                        "return_bps": row["checkpoint_return_bps"],
                        "mae_bps": row["checkpoint_mae_bps"],
                        "mfe_bps": row["checkpoint_mfe_bps"],
                        "flow_delta": row["flow_delta"],
                        "large_delta_ratio_50k": row["large_delta_ratio_50k"],
                        "oi_pct_6": row["oi_pct_6"],
                        "relative_strength_24": row["relative_strength_24"],
                        "long_pass_count": row["long_pass_count"],
                        "long_failed_components": row["long_failed_components"],
                        "short_pass_count": row["short_pass_count"],
                        "short_passed_components": row["short_passed_components"],
                    }
                    for row in ordered
                ],
            }
        )
    return output


def _entry_feature_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare the signal-candle values that passed the LONG setup."""

    first_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in records:
        if int(row["checkpoint_bars"]) == 6:
            first_by_key[row["key"]] = row
    fields = (
        "range_position48",
        "return24",
        "close_minus_ema_bps",
        "flow_delta",
        "large_delta_ratio_50k",
        "rvol20",
        "peer_basket_return_24",
        "slope24",
        "oi_pct_6",
        "oi_pct_24",
        "relative_strength_24",
        "shock_ratio",
    )
    output: dict[str, Any] = {}
    for outcome in OUTCOMES:
        subset = [row for row in first_by_key.values() if row["path_label"] == outcome]
        item: dict[str, Any] = {
            "count": len(subset),
            "signal_long_pass_7_of_7_pct": float(sum(int(row.get("signal_long_pass_count", 0)) == 7 for row in subset) / len(subset) * 100.0) if subset else None,
        }
        for field in fields:
            values = pd.to_numeric(pd.Series([row.get("signal_features", {}).get(field) for row in subset]), errors="coerce").dropna()
            item[field] = {
                "p25": float(values.quantile(0.25)) if not values.empty else None,
                "p50": float(values.quantile(0.50)) if not values.empty else None,
                "p75": float(values.quantile(0.75)) if not values.empty else None,
                "mean": float(values.mean()) if not values.empty else None,
            }
        item["large_participation_ge_0.03_pct"] = float(sum(float(row.get("signal_features", {}).get("large_delta_ratio_50k")) >= 0.03 for row in subset if _finite(row.get("signal_features", {}).get("large_delta_ratio_50k")) is not None) / len(subset) * 100.0) if subset else None
        item["flow_ge_0.05_pct"] = float(sum(float(row.get("signal_features", {}).get("flow_delta")) >= 0.05 for row in subset if _finite(row.get("signal_features", {}).get("flow_delta")) is not None) / len(subset) * 100.0) if subset else None
        output[outcome] = item
    return output


def run(*, scope_days: int = 730) -> dict[str, Any]:
    records = _rows(scope_days)
    conditions = _condition_catalog()
    by_checkpoint: dict[str, Any] = {}
    for checkpoint in (6, 12, 18, 24, 36):
        subset = [row for row in records if row["checkpoint_bars"] == checkpoint]
        total_counts = Counter(row["path_label"] for row in subset)
        by_condition: dict[str, Any] = {}
        for name, predicate in conditions.items():
            by_condition[name] = _summarize(subset, predicate)
        by_checkpoint[str(checkpoint)] = {
            "trade_count": len(subset),
            "path_counts": {name: int(total_counts.get(name, 0)) for name in OUTCOMES},
            "transition_summary": _transition_summary(subset),
            "feature_summary": _path_feature_summary(subset),
            "conditions": by_condition,
        }
    return {
        "schema_version": "long_failure_response_autopsy_v1",
        "report": "LONG_FAILURE_RESPONSE_AUTOPSY",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope_days": int(scope_days),
        "entry_latency_bars": ENTRY_LATENCY,
        "baseline_horizon_bars": BASELINE_HORIZON,
        "source": "analysis/strategy_factory/loss_recovery_horizon_analysis.py::_prepare",
        "label_definition": {
            "failure": "canonical H24 net <= 0 and H48 net <= 0",
            "late_win": "canonical H24 net <= 0 and H48 net > 0",
            "future_labels_not_features": True,
        },
        "checkpoints_are_closed_bar": True,
        "by_checkpoint": by_checkpoint,
        "entry_feature_summary": _entry_feature_summary(records),
        "failure_timeline_sample": _failure_timelines(records),
        "interpretation": "Use failure capture and late-winner capture together. A condition that captures many failures but also captures late winners is not a safe failure cut. Results are attribution only and must be evaluated with rolling, shifted/random and execution-parity tests before any runtime use.",
        "report_hash": canonical_hash({"scope_days": scope_days, "by_checkpoint": by_checkpoint}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/long_failure_response_autopsy_730d_20260827.json")
    args = parser.parse_args()
    output = Path(args.save)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    report = run(scope_days=max(60, int(args.scope_days)))
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{report['report']} | scope={report['scope_days']} records={sum(v['trade_count'] for v in report['by_checkpoint'].values())}")
    for checkpoint, data in report["by_checkpoint"].items():
        best = sorted(
            data["conditions"].items(),
            key=lambda item: (
                float(item[1]["failure_capture_pct"] or -1.0) - float(item[1]["late_winner_capture_pct"] or 0.0),
                -float(item[1]["selected_count"]),
            ),
            reverse=True,
        )[:3]
        print(f"H{checkpoint} paths={data['path_counts']} best=" + "; ".join(f"{name}:F{v['failure_capture_pct']:.1f}%/L{v['late_winner_capture_pct']:.1f}%/n{v['selected_count']}" for name, v in best))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
