# -*- coding: utf-8 -*-
"""Research-only entry-context screen for the frozen 69k LONG alpha.

This is deliberately upstream of the rejected exit work.  The signal mask,
entry timing (signal N -> N+5 open), extension mix and cost contract remain
fixed.  A candidate only filters an entry using information available on the
last closed candle before that entry.  No signal is moved, no future path label
is read, and no strategy/bundle/live file is written.

The first pre-registered families are:

* event-anchored VWAP acceptance/reclaim;
* flow persistence over the signal-to-entry bridge; and
* price/OI quadrants over the same bridge.

The report separates skipped winners, skipped losers, released trades caused
by the chronological pause scheduler, and the actual candidate equity delta.
It also emits train-fitted quantile diagnostics so a single magic threshold is
not mistaken for an indicator edge.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import (  # noqa: E402
    COMBO_DEFAULT,
    _build_events,
    _summary,
)
from analysis.strategy_factory.long_50k_rolling_loss_window_search import (  # noqa: E402
    EXTENSION_MIX,
    WindowSpec,
    apply_window,
)
from analysis.strategy_factory.long_50k_trade_autopsy import _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_entry_context_screen_730d_20260829.json"
OVERLAY = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)
REFERENCE_REPORT = "analysis/reports/long_50k_overfit_audit_730d_20260829.json"
FEATURE_NAMES = (
    "event_vwap_distance_bps",
    "event_vwap_slope_bps",
    "pullback_depth_bps",
    "flow_mean4",
    "flow_positive_fraction4",
    "price_return4_bps",
    "oi_change4_bps",
)


def _key(row: dict[str, Any]) -> tuple[str, int]:
    return str(row["symbol"]), int(row["signal_index"])


def _ts(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _array(frame: pd.DataFrame, name: str, fallback: str | None = None) -> np.ndarray:
    column = name if name in frame.columns else fallback
    if column is None or column not in frame.columns:
        return np.full(len(frame), np.nan, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)


def _finite(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def _bridge_features(row: dict[str, Any], frame: pd.DataFrame) -> dict[str, Any] | None:
    """Build only N..N+4 closed-bar features for the N+5 open entry."""

    signal = int(row["signal_index"])
    entry = int(row["entry_index"])
    end = entry - 1
    if signal < 1 or end <= signal or end >= len(frame):
        return None
    opens = _array(frame, "open")
    highs = _array(frame, "high")
    lows = _array(frame, "low")
    closes = _array(frame, "close")
    volume = _array(frame, "volume")
    flow = _array(frame, "flow_delta", "delta_ratio")
    oi = _array(frame, "open_interest")
    if not np.isfinite(closes[signal : end + 1]).all():
        return None
    # Signal-to-entry bridge is intentionally short and fixed.  The signal
    # candle is included in the event VWAP anchor; the four following closed
    # candles are the maturation bridge before the existing N+5 open.
    sl = slice(signal, end + 1)
    segment_close = closes[sl]
    segment_high = highs[sl]
    segment_low = lows[sl]
    segment_volume = np.where(np.isfinite(volume[sl]) & (volume[sl] > 0.0), volume[sl], 1.0)
    typical = (segment_high + segment_low + segment_close) / 3.0
    valid_typical = np.isfinite(typical)
    if not valid_typical.any():
        return None
    weighted = np.where(valid_typical, typical, 0.0) * segment_volume
    event_vwap_path = np.cumsum(weighted) / np.cumsum(np.where(valid_typical, segment_volume, 0.0))
    event_vwap_path = np.where(np.isfinite(event_vwap_path), event_vwap_path, np.nan)
    event_vwap = float(event_vwap_path[-1])
    if not math.isfinite(event_vwap) or event_vwap <= 0.0:
        return None
    last_close = float(closes[end])
    first_close = float(closes[signal])
    distance = (last_close / event_vwap - 1.0) * 10000.0
    slope = (event_vwap / float(event_vwap_path[0]) - 1.0) * 10000.0 if event_vwap_path[0] > 0 else np.nan
    prior_below = (segment_close[:-1] <= event_vwap_path[:-1]) if len(segment_close) > 1 else np.asarray([], dtype=bool)
    reclaim = bool(last_close > event_vwap and np.any(prior_below))
    pullback = (float(np.nanmin(segment_low[1:])) / first_close - 1.0) * 10000.0 if len(segment_low) > 1 and np.isfinite(segment_low[1:]).any() else np.nan
    bridge_flow = flow[signal + 1 : end + 1]
    bridge_flow = bridge_flow[np.isfinite(bridge_flow)]
    flow_mean = float(np.mean(bridge_flow)) if len(bridge_flow) else np.nan
    flow_positive_fraction = float(np.mean(bridge_flow > 0.0)) if len(bridge_flow) else np.nan
    price_return = (last_close / first_close - 1.0) * 10000.0 if first_close > 0.0 else np.nan
    oi_start = float(oi[signal]) if signal < len(oi) else np.nan
    oi_end = float(oi[end]) if end < len(oi) else np.nan
    oi_change = (oi_end / oi_start - 1.0) * 10000.0 if math.isfinite(oi_start) and oi_start > 0.0 and math.isfinite(oi_end) else np.nan
    if math.isfinite(price_return) and math.isfinite(oi_change):
        price_up = price_return >= 0.0
        oi_up = oi_change >= 0.0
        quadrant = ("UP" if price_up else "DOWN") + "_" + ("UP" if oi_up else "DOWN")
    else:
        quadrant = "MISSING"
    return {
        "trade_key": f"{row['symbol']}:{int(row['signal_index'])}",
        "symbol": str(row["symbol"]),
        "signal_index": signal,
        "signal_time": str(row["signal_time"]),
        "entry_index": entry,
        "event_vwap": event_vwap,
        "event_vwap_distance_bps": _finite(distance),
        "event_vwap_slope_bps": _finite(slope),
        "avwap_reclaim": reclaim,
        "pullback_depth_bps": _finite(pullback),
        "flow_mean4": _finite(flow_mean),
        "flow_positive_fraction4": _finite(flow_positive_fraction),
        "price_return4_bps": _finite(price_return),
        "oi_change4_bps": _finite(oi_change),
        "oi_price_quadrant": quadrant,
        "net_return_bps": float(row.get("net_return_bps", 0.0)),
    }


def _feature_map(rows: list[dict[str, Any]], frames: dict[str, pd.DataFrame]) -> dict[tuple[str, int], dict[str, Any]]:
    output: dict[tuple[str, int], dict[str, Any]] = {}
    for row in rows:
        features = _bridge_features(row, frames[str(row["symbol"])])
        if features is not None:
            output[_key(row)] = features
    return output


def _periods(rows: list[dict[str, Any]]) -> dict[str, pd.Timestamp]:
    ordered = sorted(rows, key=lambda r: _ts(r["signal_time"]))
    times = [_ts(row["signal_time"]) for row in ordered]
    return {
        "tune_start": times[max(1, int(len(times) * 0.60))],
        "lock_start": times[max(2, int(len(times) * 0.80))],
        "recent_start": max(times) - pd.Timedelta(days=120),
    }


def _slice(rows: list[dict[str, Any]], start: pd.Timestamp | None, end: pd.Timestamp | None) -> list[dict[str, Any]]:
    return [row for row in rows if (start is None or _ts(row["signal_time"]) >= start) and (end is None or _ts(row["signal_time"]) < end)]


def _summary_windows(rows: list[dict[str, Any]], boundaries: dict[str, pd.Timestamp]) -> dict[str, Any]:
    return {
        "full": _summary(rows),
        "train": _summary(_slice(rows, None, boundaries["tune_start"])),
        "tune": _summary(_slice(rows, boundaries["tune_start"], boundaries["lock_start"])),
        "lockbox": _summary(_slice(rows, boundaries["lock_start"], None)),
        "recent_120d": _summary(_slice(rows, boundaries["recent_start"], None)),
    }


def _comparison(core: list[dict[str, Any]], candidate: list[dict[str, Any]], raw: list[dict[str, Any]]) -> dict[str, Any]:
    core_by_key = {_key(row): row for row in core}
    candidate_by_key = {_key(row): row for row in candidate}
    raw_by_key = {_key(row): row for row in raw}
    removed = set(core_by_key) - set(candidate_by_key)
    added = set(candidate_by_key) - set(core_by_key)
    skipped_winners = [float(core_by_key[key].get("net_return_bps", 0.0)) for key in removed if float(core_by_key[key].get("net_return_bps", 0.0)) > 0.0]
    skipped_losers = [float(core_by_key[key].get("net_return_bps", 0.0)) for key in removed if float(core_by_key[key].get("net_return_bps", 0.0)) < 0.0]
    added_values = [float(candidate_by_key[key].get("net_return_bps", 0.0)) for key in added]
    return {
        "core_accepted_trades": len(core_by_key),
        "candidate_accepted_trades": len(candidate_by_key),
        "raw_filter_universe": len(raw_by_key),
        "core_removed_count": len(removed),
        "candidate_added_after_scheduler_count": len(added),
        "skipped_winner_cost_bps": float(sum(skipped_winners)),
        "skipped_winner_count": len(skipped_winners),
        "skipped_loser_benefit_bps": float(-sum(skipped_losers)),
        "skipped_loser_count": len(skipped_losers),
        "candidate_added_bps": float(sum(added_values)),
        "candidate_added_count": len(added_values),
        "full_net_delta_bps": float(_summary(candidate)["net_return_bps"] - _summary(core)["net_return_bps"]),
        "candidate_minus_core_trade_count": len(candidate_by_key) - len(core_by_key),
    }


def _condition(name: str, f: dict[str, Any]) -> bool:
    finite = lambda key: f.get(key) is not None and math.isfinite(float(f[key]))
    if name == "avwap_above":
        return finite("event_vwap_distance_bps") and float(f["event_vwap_distance_bps"]) >= 0.0
    if name == "avwap_reclaim":
        return bool(f.get("avwap_reclaim"))
    if name == "avwap_pullback25_reclaim":
        return bool(f.get("avwap_reclaim")) and finite("pullback_depth_bps") and float(f["pullback_depth_bps"]) <= -25.0
    if name == "flow_persistent":
        return finite("flow_mean4") and finite("flow_positive_fraction4") and float(f["flow_mean4"]) >= 0.0 and float(f["flow_positive_fraction4"]) >= 0.75
    if name == "oi_price_up":
        return f.get("oi_price_quadrant") == "UP_UP"
    if name == "oi_flush_reclaim":
        return f.get("oi_price_quadrant") == "UP_DOWN"
    if name == "avwap_flow":
        return _condition("avwap_reclaim", f) and _condition("flow_persistent", f)
    if name == "avwap_flow_oi_up":
        return _condition("avwap_flow", f) and _condition("oi_price_up", f)
    if name == "avwap_flow_oi_down":
        return _condition("avwap_flow", f) and _condition("oi_flush_reclaim", f)
    raise ValueError(f"unknown condition: {name}")


POLICIES: tuple[dict[str, str], ...] = (
    {"name": "avwap_above", "description": "Last pre-entry close is above event-anchored VWAP."},
    {"name": "avwap_reclaim", "description": "Bridge dipped below event VWAP and reclaimed it on the last closed bar."},
    {"name": "avwap_pullback25_reclaim", "description": "At least 25 bps bridge pullback, then event-VWAP reclaim."},
    {"name": "flow_persistent", "description": "Bridge flow mean non-negative and at least 3/4 bars positive."},
    {"name": "oi_price_up", "description": "Price up and OI up over the signal-to-entry bridge."},
    {"name": "oi_flush_reclaim", "description": "Price up while OI contracts over the bridge (squeeze/release proxy)."},
    {"name": "avwap_flow", "description": "Event-VWAP reclaim plus persistent positive flow."},
    {"name": "avwap_flow_oi_up", "description": "VWAP reclaim, persistent flow and price-up/OI-up quadrant."},
    {"name": "avwap_flow_oi_down", "description": "VWAP reclaim, persistent flow and price-up/OI-down quadrant."},
)


def _quantile_diagnostics(rows: list[dict[str, Any]], features: dict[tuple[str, int], dict[str, Any]], boundaries: dict[str, pd.Timestamp]) -> dict[str, Any]:
    by_key = {_key(row): row for row in rows}
    output: dict[str, Any] = {}
    train_keys = [key for key, row in by_key.items() if _ts(row["signal_time"]) < boundaries["tune_start"]]
    for feature in FEATURE_NAMES:
        train_values = np.asarray([float(features[key][feature]) for key in train_keys if key in features and features[key].get(feature) is not None], dtype=float)
        train_values = train_values[np.isfinite(train_values)]
        if len(train_values) < 20:
            output[feature] = {"status": "INSUFFICIENT", "train_count": int(len(train_values))}
            continue
        edges = np.unique(np.nanquantile(train_values, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]))
        if len(edges) < 3:
            output[feature] = {"status": "NO_SEPARATION", "train_count": int(len(train_values)), "edges": edges.tolist()}
            continue
        buckets: list[list[dict[str, Any]]] = [[] for _ in range(len(edges) - 1)]
        for key, row in by_key.items():
            value = features.get(key, {}).get(feature)
            if value is None or not math.isfinite(float(value)):
                continue
            bucket = int(np.searchsorted(edges, float(value), side="right") - 1)
            bucket = min(max(bucket, 0), len(buckets) - 1)
            buckets[bucket].append(row)
        output[feature] = {
            "status": "OK",
            "train_count": int(len(train_values)),
            "train_fitted_edges": edges.tolist(),
            "buckets": [{"quantile": f"Q{i + 1}", **_summary(bucket)} for i, bucket in enumerate(buckets)],
        }
    return output


def _coverage(rows: list[dict[str, Any]], features: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    keys = {_key(row) for row in rows}
    result: dict[str, Any] = {"rows": len(rows), "feature_rows": len(keys & set(features))}
    for feature in FEATURE_NAMES + ("oi_price_quadrant",):
        values = [features[key].get(feature) for key in keys if key in features]
        valid = [value for value in values if value is not None and (not isinstance(value, float) or math.isfinite(value))]
        result[feature] = {"valid": len(valid), "coverage_pct": float(100.0 * len(valid) / len(rows)) if rows else None}
    return result


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    raw_base, raw_stress = _build_events(combo_path, EXTENSION_MIX)
    core, core_diag = apply_window(raw_base, OVERLAY)
    core_stress, stress_diag = apply_window(raw_stress, OVERLAY)
    core.sort(key=lambda row: _ts(row["signal_time"]))
    core_stress.sort(key=lambda row: _ts(row["signal_time"]))
    raw_base.sort(key=lambda row: _ts(row["signal_time"]))
    raw_stress.sort(key=lambda row: _ts(row["signal_time"]))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    features = _feature_map(raw_base, frames)
    boundaries = _periods(core)
    policies: list[dict[str, Any]] = []
    for spec in POLICIES:
        allowed = {key for key, feat in features.items() if _condition(spec["name"], feat)}
        filtered = [row for row in raw_base if _key(row) in allowed]
        filtered_stress = [row for row in raw_stress if _key(row) in allowed]
        candidate, diag = apply_window(filtered, OVERLAY)
        candidate_stress, stress_diag_candidate = apply_window(filtered_stress, OVERLAY)
        candidate.sort(key=lambda row: _ts(row["signal_time"]))
        candidate_stress.sort(key=lambda row: _ts(row["signal_time"]))
        policies.append({
            "name": spec["name"],
            "description": spec["description"],
            "filter_universe_count": len(filtered),
            "filter_removed_count": len(raw_base) - len(filtered),
            "summary": _summary_windows(candidate, boundaries),
            "stress": _summary(candidate_stress),
            "comparison_vs_core": _comparison(core, candidate, raw_base),
            "scheduler": {"accepted": len(candidate), "skipped_global_pause": int(diag["skipped_trades"]), "stress_accepted": len(candidate_stress), "stress_skipped_global_pause": int(stress_diag_candidate["skipped_trades"])},
        })
    report: dict[str, Any] = {
        "schema_version": "long_50k_entry_context_screen_v1",
        "report": "LONG_50K_ENTRY_CONTEXT_SCREEN",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "source": {"reference_report": REFERENCE_REPORT, "combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "extension_mix": EXTENSION_MIX},
        "contract": {
            "core_frozen": True,
            "signal_candle": "closed signal N",
            "bridge": "N..N+4 closed candles only",
            "entry": "unchanged N+5 open",
            "entry_filter_only": True,
            "cost_and_overlay": OVERLAY.__dict__,
            "no_future_labels": True,
            "stress_separate": True,
        },
        "reference_core": {"summary": _summary_windows(core, boundaries), "stress": _summary(core_stress), "raw_input": len(raw_base), "accepted": len(core), "skipped": int(core_diag["skipped_trades"]), "stress_skipped": int(stress_diag["skipped_trades"])},
        "feature_coverage": _coverage(core, features),
        "feature_quantile_diagnostics": _quantile_diagnostics(core, features, boundaries),
        "policies": policies,
        "decision": {"status": "RESEARCH_MORE", "rule": "No filter is accepted from full sample alone; require broad train-fitted neighborhood, lockbox improvement, stress non-deterioration and no concentration/skipped-winner problem.", "core_69k_untouched": True},
    }
    report["report_hash"] = canonical_hash(report)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combo", default=str(COMBO_DEFAULT))
    parser.add_argument("--save", default=str(SAVE_DEFAULT))
    args = parser.parse_args()
    report = run(combo_path=Path(args.combo), save_path=Path(args.save))
    base = report["reference_core"]["summary"]["full"]
    print("CORE", "n", base["trade_count"], "full", round(base["net_return_bps"], 2), "stress", round(report["reference_core"]["stress"]["net_return_bps"], 2))
    for item in report["policies"]:
        c = item["comparison_vs_core"]
        print(item["name"], "n", item["summary"]["full"]["trade_count"], "full", round(item["summary"]["full"]["net_return_bps"], 2), "delta", round(c["full_net_delta_bps"], 2), "skipW", round(c["skipped_winner_cost_bps"], 2), "skipL", round(c["skipped_loser_benefit_bps"], 2), "lock", round(item["summary"]["lockbox"]["net_return_bps"], 2))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
