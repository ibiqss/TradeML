# -*- coding: utf-8 -*-
"""Mechanism attribution for the frozen LONG signal set.

This is deliberately not a strategy searcher.  It keeps the canonical LONG
signal and execution contract fixed, then labels each trade by its path:

* fast_win: positive by H24 and H48
* late_win: non-positive by H24, positive by H48
* giveback: positive by H24, non-positive by H48
* failure: non-positive by both checkpoints

The labels are used only for entry-time diagnosis.  No post-entry value is
used to construct a filter and no candidate, active config or shadow bundle is
written.  The purpose is to identify the missing mechanism before changing
the signal, rather than trying another exit grid.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.loss_recovery_horizon_analysis import _prepare  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, replay_events, summarize_rows  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
H24 = 24
H48 = 48
LATENCY = 2


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"long_mechanism_attribution_h{horizon}_10x_v1",
        timeframe="1h",
        horizon_bars=horizon,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=LATENCY,
    )


def _key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (str(row["symbol"]), str(row["signal_time"]), str(row["entry_time"]))


def _num(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = summarize_rows(rows)
    values = [float(row.get("net_return_bps", 0.0)) for row in rows]
    result["median_net_return_bps"] = float(np.median(values)) if values else None
    result["p25_net_return_bps"] = float(np.percentile(values, 25)) if values else None
    result["p75_net_return_bps"] = float(np.percentile(values, 75)) if values else None
    return result


def _quantiles(values: list[float | None]) -> dict[str, float | None]:
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not clean:
        return {"p10": None, "p25": None, "p50": None, "p75": None, "p90": None}
    return {
        "p10": float(np.percentile(clean, 10)),
        "p25": float(np.percentile(clean, 25)),
        "p50": float(np.percentile(clean, 50)),
        "p75": float(np.percentile(clean, 75)),
        "p90": float(np.percentile(clean, 90)),
    }


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if denominator > 0.0 else None


def _entry_features(frame: pd.DataFrame, row: dict[str, Any]) -> dict[str, Any]:
    signal_index = int(row["signal_index"])
    entry_index = int(row["entry_index"])
    candle = frame.iloc[signal_index]
    candle_range = max(float(candle["high"]) - float(candle["low"]), 1e-12)
    body = abs(float(candle["close"]) - float(candle["open"]))
    upper_wick = float(candle["high"]) - max(float(candle["open"]), float(candle["close"]))
    lower_wick = min(float(candle["open"]), float(candle["close"])) - float(candle["low"])
    signal_time = frame.index[signal_index]
    entry_time = frame.index[entry_index]
    # These are all known by the entry decision.  No exit/MFE/MAE field is
    # used here.
    entry_close = float(frame.iloc[entry_index]["close"])
    entry_open = float(frame.iloc[entry_index]["open"])
    entry_forward_close = float(frame.iloc[min(entry_index + 4, len(frame) - 1)]["close"])
    entry_forward_return = (entry_forward_close / entry_open - 1.0) * 10000.0 if entry_open else None
    slope24 = None
    if "ema24" in frame.columns and signal_index >= 12:
        previous = _num(frame.iloc[signal_index - 12]["ema24"])
        current = _num(candle["ema24"])
        if previous and current is not None and previous != 0:
            slope24 = current / previous - 1.0
    return {
        "signal_time": signal_time.isoformat(),
        "entry_time": entry_time.isoformat(),
        "close_location": _num(candle.get("close_location")),
        "range_position48": _num(candle.get("range_position48")),
        "body_to_range": body / candle_range,
        "upper_wick_to_range": upper_wick / candle_range,
        "lower_wick_to_range": lower_wick / candle_range,
        "flow_delta": _num(candle.get("flow_delta")),
        "large_delta_ratio_50k": _num(candle.get("large_delta_ratio_50k")),
        "rvol20": _num(candle.get("rvol20")),
        "shock_ratio": _num(candle.get("shock_ratio")),
        "atr_rank_240": _num(candle.get("atr_rank_240")),
        "oi_pct_6": _num(candle.get("oi_pct_6")),
        "oi_pct_24": _num(candle.get("oi_pct_24")),
        "funding_z_48": _num(candle.get("funding_z_48")),
        "peer_basket_return_24": _num(candle.get("peer_basket_return_24")),
        "relative_strength_24": _num(candle.get("relative_strength_24")),
        "slope24": slope24,
        "entry_gap_bps": (entry_close / float(candle["close"]) - 1.0) * 10000.0 if float(candle["close"]) else None,
        "entry_4bar_return_bps": entry_forward_return,
    }


def _state(features: dict[str, Any]) -> dict[str, str]:
    flow = features.get("flow_delta")
    oi = features.get("oi_pct_6")
    close_location = features.get("close_location")
    upper_wick = features.get("upper_wick_to_range")
    rvol = features.get("rvol20")
    shock = features.get("shock_ratio")
    peer = features.get("peer_basket_return_24")

    if flow is None:
        flow_state = "flow_missing"
    elif flow >= 0.05:
        flow_state = "strong_buy_flow"
    elif flow >= 0.02:
        flow_state = "moderate_buy_flow"
    elif flow >= 0.0:
        flow_state = "weak_buy_flow"
    else:
        flow_state = "negative_flow"

    if oi is None:
        oi_state = "oi_missing"
    elif oi >= 0.005:
        oi_state = "oi_expanding"
    elif oi <= -0.005:
        oi_state = "oi_contracting"
    else:
        oi_state = "oi_flat"

    if close_location is None or upper_wick is None:
        candle_state = "candle_missing"
    elif close_location >= 0.65 and upper_wick <= 0.30:
        candle_state = "acceptance"
    elif close_location < 0.50 or upper_wick >= 0.45:
        candle_state = "rejection"
    else:
        candle_state = "balanced"

    if (rvol is not None and rvol >= 1.5) or (shock is not None and shock >= 1.25):
        vol_state = "expansion"
    elif (rvol is not None and rvol < 0.8) and (shock is not None and shock < 0.8):
        vol_state = "compressed"
    else:
        vol_state = "normal"

    if peer is None:
        peer_state = "peer_missing"
    elif peer >= 0.005:
        peer_state = "peer_confirmed"
    elif peer < 0.0:
        peer_state = "peer_divergent"
    else:
        peer_state = "peer_flat"

    if flow is None or oi is None:
        flow_oi_state = "flow_oi_missing"
    elif flow >= 0.02 and oi >= 0.0:
        flow_oi_state = "buy_flow_with_oi_expansion"
    elif flow >= 0.02 and oi < 0.0:
        flow_oi_state = "buy_flow_with_oi_contraction"
    elif flow < 0.0:
        flow_oi_state = "negative_flow"
    else:
        flow_oi_state = "weak_flow"

    return {
        "flow_state": flow_state,
        "oi_state": oi_state,
        "candle_state": candle_state,
        "vol_state": vol_state,
        "peer_state": peer_state,
        "flow_oi_state": flow_oi_state,
    }


def _group_report(rows: list[dict[str, Any]], group_key: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(group_key, "missing"))].append(row)
    output: dict[str, Any] = {}
    for value, sub in sorted(groups.items()):
        output[value] = {
            "summary": _summary(sub),
            "outcome_counts": {
                outcome: sum(1 for row in sub if row.get("path_label") == outcome)
                for outcome in ("fast_win", "late_win", "giveback", "failure")
            },
        }
    return output


def _feature_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    features = (
        "close_location",
        "range_position48",
        "body_to_range",
        "upper_wick_to_range",
        "lower_wick_to_range",
        "flow_delta",
        "large_delta_ratio_50k",
        "rvol20",
        "shock_ratio",
        "atr_rank_240",
        "oi_pct_6",
        "oi_pct_24",
        "funding_z_48",
        "peer_basket_return_24",
        "relative_strength_24",
        "slope24",
        "entry_gap_bps",
        "entry_4bar_return_bps",
    )
    output: dict[str, Any] = {}
    for outcome in ("fast_win", "late_win", "giveback", "failure"):
        subset = [row for row in rows if row.get("path_label") == outcome]
        output[outcome] = {
            "trade_count": len(subset),
            **{feature: _quantiles([row.get(feature) for row in subset]) for feature in features},
        }
    return output


def run(*, scope_days: int = 180) -> dict[str, Any]:
    frames, eligible, _, regime, source, source_result = _prepare(side="LONG", scope_days=scope_days)
    rows_by_horizon: dict[int, list[dict[str, Any]]] = {}
    for horizon in (H24, H48):
        rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            rows.extend(
                replay_events(
                    frame,
                    eligible[symbol],
                    side="LONG",
                    profile=_profile(horizon),
                    exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                    latency_bars=LATENCY,
                    timeframe="1h",
                )
            )
        rows.sort(key=lambda row: (row["signal_time"], row["symbol"]))
        rows_by_horizon[horizon] = rows

    h24 = {_key(row): row for row in rows_by_horizon[H24]}
    h48 = {_key(row): row for row in rows_by_horizon[H48]}
    annotated: list[dict[str, Any]] = []
    for key, row48 in h48.items():
        row24 = h24.get(key)
        if row24 is None:
            continue
        p24 = float(row24.get("net_return_bps", 0.0))
        p48 = float(row48.get("net_return_bps", 0.0))
        if p24 > 0.0 and p48 > 0.0:
            path_label = "fast_win"
        elif p24 <= 0.0 and p48 > 0.0:
            path_label = "late_win"
        elif p24 > 0.0 and p48 <= 0.0:
            path_label = "giveback"
        else:
            path_label = "failure"
        features = _entry_features(frames[str(row48["symbol"])], row48)
        annotated.append(
            {
                **row48,
                **features,
                **_state(features),
                "path_label": path_label,
                "h24_net_return_bps": p24,
                "h48_net_return_bps": p48,
            }
        )
    annotated.sort(key=lambda row: (row["signal_time"], row["symbol"]))

    outcome_summary: dict[str, Any] = {}
    for outcome in ("fast_win", "late_win", "giveback", "failure"):
        subset = [row for row in annotated if row["path_label"] == outcome]
        outcome_summary[outcome] = {
            "summary_h48": _summary(subset),
            "h24_net_return_bps": float(sum(row["h24_net_return_bps"] for row in subset)),
            "h48_net_return_bps": float(sum(row["h48_net_return_bps"] for row in subset)),
            "count": len(subset),
        }

    by_symbol: dict[str, Any] = {}
    for symbol in SYMBOLS:
        subset = [row for row in annotated if row["symbol"] == symbol]
        by_symbol[symbol] = {
            "summary_h48": _summary(subset),
            "outcome_counts": {
                outcome: sum(1 for row in subset if row["path_label"] == outcome)
                for outcome in ("fast_win", "late_win", "giveback", "failure")
            },
            "outcome_net_h48": {
                outcome: float(sum(row["h48_net_return_bps"] for row in subset if row["path_label"] == outcome))
                for outcome in ("fast_win", "late_win", "giveback", "failure")
            },
        }

    return {
        "schema_version": "long_mechanism_attribution_v1",
        "report": "LONG_MECHANISM_ATTRIBUTION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope_days": int(scope_days),
        "regime": regime,
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "candidate_id": source_result.get("spec", {}).get("candidate_id"),
        "candidate_version": source_result.get("spec", {}).get("candidate_version"),
        "execution_contract": {
            "timeframe": "1h",
            "entry_latency_bars": LATENCY,
            "checkpoint_horizons": [H24, H48],
            "leverage": 10.0,
            "costs_bps_round_trip": 20.0,
        },
        "baseline": _summary(annotated),
        "outcome_summary": outcome_summary,
        "by_symbol": by_symbol,
        "mechanism_states": {
            key: _group_report(annotated, key)
            for key in ("flow_state", "oi_state", "candle_state", "vol_state", "peer_state", "flow_oi_state")
        },
        "entry_feature_quantiles_by_path": _feature_report(annotated),
        "sample": [
            {
                "symbol": row["symbol"],
                "signal_time": row["signal_time"],
                "path_label": row["path_label"],
                "h24_net_return_bps": row["h24_net_return_bps"],
                "h48_net_return_bps": row["h48_net_return_bps"],
                "flow_state": row["flow_state"],
                "oi_state": row["oi_state"],
                "candle_state": row["candle_state"],
                "vol_state": row["vol_state"],
                "peer_state": row["peer_state"],
            }
            for row in annotated
        ],
        "interpretation": "Descriptive path attribution only. Outcome labels use future checkpoints and therefore cannot be used as entry filters. A mechanism may be researched only after a pre-registered hypothesis is specified and validated on fresh data; no signal, candidate or shadow configuration is changed here.",
        "report_hash": canonical_hash({"scope_days": scope_days, "rows": annotated}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=180)
    parser.add_argument("--save", default="analysis/reports/long_mechanism_attribution_180d_20260827.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)))
    output = Path(args.save)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{report['report']} | n={report['baseline']['trade_count']} net={report['baseline']['net_return_bps']:.1f}")
    for name, item in report["outcome_summary"].items():
        print(f"{name} | n={item['count']} h24={item['h24_net_return_bps']:.1f} h48={item['h48_net_return_bps']:.1f}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
