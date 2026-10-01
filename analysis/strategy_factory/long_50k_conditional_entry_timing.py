# -*- coding: utf-8 -*-
"""Causal conditional-entry probe for the frozen 69k LONG event stream.

The signal mask and the 69k exit calendar are held fixed.  This is a paired
entry-timing diagnostic, not a new alpha or a production strategy: after the
recorded N+5 entry, a policy may wait up to a small pre-registered number of
closed candles for event-VWAP/flow/OI acceptance.  If no trigger arrives, the
policy either keeps the original N+5 entry or enters at the declared timeout.

All decisions use bars through ``entry_index - 1`` and execute at the next
open.  Keeping the original exit index isolates entry quality from horizon
selection; a future live implementation must re-run its exit profile before
any promotion.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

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
from analysis.strategy_factory.long_50k_entry_context_screen import (  # noqa: E402
    _comparison,
    _periods,
    _summary_windows,
)
from analysis.strategy_factory.long_50k_rolling_loss_window_search import (  # noqa: E402
    EXTENSION_MIX,
    WindowSpec,
    apply_window,
)
from analysis.strategy_factory.long_50k_trade_autopsy import _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402


SAVE_DEFAULT = ROOT / "analysis/reports/long_50k_conditional_entry_timing_730d_20260829.json"
OVERLAY = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)
REFERENCE_REPORT = "analysis/reports/long_50k_overfit_audit_730d_20260829.json"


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


def _state(row: dict[str, Any], frame: pd.DataFrame, current: int) -> dict[str, Any] | None:
    signal = int(row["signal_index"])
    if current <= signal or current >= len(frame):
        return None
    closes = _array(frame, "close")
    highs = _array(frame, "high")
    lows = _array(frame, "low")
    volume = _array(frame, "volume")
    flow = _array(frame, "flow_delta", "delta_ratio")
    oi = _array(frame, "open_interest")
    if not np.isfinite(closes[signal : current + 1]).all():
        return None
    segment = slice(signal, current + 1)
    seg_close = closes[segment]
    seg_high = highs[segment]
    seg_low = lows[segment]
    seg_volume = np.where(np.isfinite(volume[segment]) & (volume[segment] > 0.0), volume[segment], 1.0)
    typical = (seg_high + seg_low + seg_close) / 3.0
    valid = np.isfinite(typical)
    if not valid.any():
        return None
    vwap_path = np.cumsum(np.where(valid, typical, 0.0) * seg_volume) / np.cumsum(np.where(valid, seg_volume, 0.0))
    if not np.isfinite(vwap_path).all() or float(vwap_path[-1]) <= 0.0:
        return None
    last_close = float(closes[current])
    signal_close = float(closes[signal])
    flow_window = flow[max(signal + 1, current - 3) : current + 1]
    flow_window = flow_window[np.isfinite(flow_window)]
    flow_mean4 = float(flow_window.mean()) if len(flow_window) else np.nan
    flow_positive_fraction4 = float(np.mean(flow_window > 0.0)) if len(flow_window) else np.nan
    oi_start = float(oi[signal]) if signal < len(oi) else np.nan
    oi_end = float(oi[current]) if current < len(oi) else np.nan
    oi_change4 = (oi_end / oi_start - 1.0) * 10000.0 if math.isfinite(oi_start) and oi_start > 0.0 and math.isfinite(oi_end) else np.nan
    price_return4 = (last_close / signal_close - 1.0) * 10000.0 if signal_close > 0.0 else np.nan
    if math.isfinite(price_return4) and math.isfinite(oi_change4):
        quadrant = ("UP" if price_return4 >= 0.0 else "DOWN") + "_" + ("UP" if oi_change4 >= 0.0 else "DOWN")
    else:
        quadrant = "MISSING"
    prior_below = seg_close[:-1] <= vwap_path[:-1]
    return {
        "event_vwap_distance_bps": (last_close / float(vwap_path[-1]) - 1.0) * 10000.0,
        "avwap_reclaim": bool(last_close > float(vwap_path[-1]) and np.any(prior_below)),
        "pullback_depth_bps": (float(np.nanmin(seg_low[1:])) / signal_close - 1.0) * 10000.0 if len(seg_low) > 1 and np.isfinite(seg_low[1:]).any() else np.nan,
        "flow_mean4": flow_mean4,
        "flow_positive_fraction4": flow_positive_fraction4,
        "price_return4_bps": price_return4,
        "oi_change4_bps": oi_change4,
        "oi_price_quadrant": quadrant,
    }


def _state_series(row: dict[str, Any], frame: pd.DataFrame, max_wait: int) -> dict[int, dict[str, Any]]:
    """Precompute the short bridge once for every possible delayed entry."""

    signal = int(row["signal_index"])
    baseline_entry = int(row["entry_index"])
    exit_index = int(row["exit_index"])
    last = min(baseline_entry + int(max_wait) - 1, exit_index - 1, len(frame) - 1)
    if last <= signal:
        return {}
    closes = _array(frame, "close")
    highs = _array(frame, "high")
    lows = _array(frame, "low")
    volume = _array(frame, "volume")
    flow = _array(frame, "flow_delta", "delta_ratio")
    oi = _array(frame, "open_interest")
    segment_close = closes[signal : last + 1]
    segment_high = highs[signal : last + 1]
    segment_low = lows[signal : last + 1]
    segment_volume = np.where(np.isfinite(volume[signal : last + 1]) & (volume[signal : last + 1] > 0.0), volume[signal : last + 1], 1.0)
    typical = (segment_high + segment_low + segment_close) / 3.0
    valid = np.isfinite(typical)
    if not valid.any() or not np.isfinite(segment_close).all():
        return {}
    vwap_path = np.cumsum(np.where(valid, typical, 0.0) * segment_volume) / np.cumsum(np.where(valid, segment_volume, 0.0))
    if not np.isfinite(vwap_path).all() or np.any(vwap_path <= 0.0):
        return {}
    output: dict[int, dict[str, Any]] = {}
    signal_close = float(closes[signal])
    running_low = np.inf
    for current in range(signal + 1, last + 1):
        rel = current - signal
        if math.isfinite(float(lows[current])):
            running_low = min(running_low, float(lows[current]))
        window = flow[max(signal + 1, current - 3) : current + 1]
        window = window[np.isfinite(window)]
        flow_mean4 = float(window.mean()) if len(window) else np.nan
        flow_positive_fraction4 = float(np.mean(window > 0.0)) if len(window) else np.nan
        oi_start = float(oi[signal]) if signal < len(oi) else np.nan
        oi_end = float(oi[current]) if current < len(oi) else np.nan
        oi_change4 = (oi_end / oi_start - 1.0) * 10000.0 if math.isfinite(oi_start) and oi_start > 0.0 and math.isfinite(oi_end) else np.nan
        price_return4 = (float(closes[current]) / signal_close - 1.0) * 10000.0 if signal_close > 0.0 else np.nan
        if math.isfinite(price_return4) and math.isfinite(oi_change4):
            quadrant = ("UP" if price_return4 >= 0.0 else "DOWN") + "_" + ("UP" if oi_change4 >= 0.0 else "DOWN")
        else:
            quadrant = "MISSING"
        prior_below = segment_close[:rel] <= vwap_path[:rel]
        output[current] = {
            "event_vwap_distance_bps": (float(closes[current]) / float(vwap_path[rel]) - 1.0) * 10000.0,
            "avwap_reclaim": bool(float(closes[current]) > float(vwap_path[rel]) and np.any(prior_below)),
            "pullback_depth_bps": (running_low / signal_close - 1.0) * 10000.0 if math.isfinite(running_low) and signal_close > 0.0 else np.nan,
            "flow_mean4": flow_mean4,
            "flow_positive_fraction4": flow_positive_fraction4,
            "price_return4_bps": price_return4,
            "oi_change4_bps": oi_change4,
            "oi_price_quadrant": quadrant,
        }
    return output


def _trigger(name: str, state: dict[str, Any]) -> bool:
    finite = lambda key: state.get(key) is not None and math.isfinite(float(state[key]))
    avwap = bool(state.get("avwap_reclaim"))
    flow = finite("flow_mean4") and finite("flow_positive_fraction4") and float(state["flow_mean4"]) >= 0.0 and float(state["flow_positive_fraction4"]) >= 0.75
    if name == "avwap_reclaim":
        return avwap
    if name == "pullback25_reclaim":
        return avwap and finite("pullback_depth_bps") and float(state["pullback_depth_bps"]) <= -25.0
    if name == "pullback50_reclaim":
        return avwap and finite("pullback_depth_bps") and float(state["pullback_depth_bps"]) <= -50.0
    if name == "flow_persistent":
        return flow
    if name == "avwap_flow":
        return avwap and flow
    if name == "avwap_flow_oi_up":
        return avwap and flow and state.get("oi_price_quadrant") == "UP_UP"
    if name == "avwap_flow_oi_down":
        return avwap and flow and state.get("oi_price_quadrant") == "UP_DOWN"
    raise ValueError(f"unknown trigger: {name}")


POLICIES: tuple[dict[str, Any], ...] = tuple(
    {"name": f"{trigger}_wait{wait}_fallback_{fallback}", "trigger": trigger, "max_wait": wait, "fallback": fallback}
    for trigger in ("avwap_reclaim", "pullback25_reclaim", "pullback50_reclaim", "flow_persistent", "avwap_flow", "avwap_flow_oi_up", "avwap_flow_oi_down")
    for wait in (4, 8, 12)
    for fallback in ("baseline", "timeout")
)


def _reprice(row: dict[str, Any], frame: pd.DataFrame, entry_index: int, *, stress: bool, max_wait: int, trigger: str, fallback: str) -> dict[str, Any] | None:
    baseline_entry = int(row["entry_index"])
    exit_index = int(row["exit_index"])
    if entry_index > exit_index or entry_index >= len(frame):
        return None
    opens = _array(frame, "open")
    closes = _array(frame, "close")
    entry_price = float(opens[entry_index])
    exit_price = float(row.get("exit_price", closes[exit_index]))
    if not (math.isfinite(entry_price) and entry_price > 0.0 and math.isfinite(exit_price)):
        return None
    updated = dict(row)
    gross = (exit_price / entry_price - 1.0) * 10000.0
    fees = float(row.get("fees_bps", 0.0))
    slippage = float(row.get("slippage_bps", 0.0))
    stress_bps = float(row.get("stress_bps", 0.0)) if stress else 0.0
    updated.update({
        "entry_index": int(entry_index),
        "entry_time": pd.Timestamp(frame.index[entry_index]).isoformat(),
        "entry_price": entry_price,
        "exit_index": exit_index,
        "exit_time": pd.Timestamp(frame.index[exit_index]).isoformat(),
        "exit_price": exit_price,
        "gross_return_bps": float(gross),
        "net_return_bps": float(gross - fees - slippage - stress_bps),
        "stress_bps": stress_bps,
        "entry_delay_bars": int(entry_index - baseline_entry),
        "entry_trigger": trigger if entry_index != baseline_entry else "BASELINE_ENTRY",
        "entry_fallback": fallback if entry_index != baseline_entry else "BASELINE_ENTRY",
        "entry_timing_diagnostic": True,
    })
    return updated


def _conditional_row(row: dict[str, Any], frame: pd.DataFrame, states: dict[int, dict[str, Any]], policy: dict[str, Any], *, stress: bool) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    baseline_entry = int(row["entry_index"])
    exit_index = int(row["exit_index"])
    trigger = str(policy["trigger"])
    max_wait = int(policy["max_wait"])
    selected = baseline_entry
    trigger_wait: int | None = None
    for candidate_entry in range(baseline_entry, min(baseline_entry + max_wait + 1, exit_index + 1)):
        current = candidate_entry - 1
        state = states.get(current)
        if state is None:
            continue
        if _trigger(trigger, state):
            selected = candidate_entry
            trigger_wait = candidate_entry - baseline_entry
            break
    else:
        if policy["fallback"] == "timeout":
            selected = min(baseline_entry + max_wait, exit_index)
    updated = _reprice(row, frame, selected, stress=stress, max_wait=max_wait, trigger=trigger, fallback=str(policy["fallback"]))
    diagnostics = {"triggered": trigger_wait is not None, "trigger_wait": trigger_wait, "entry_delay_bars": int(selected - baseline_entry), "timeout_fallback": trigger_wait is None and selected != baseline_entry}
    return updated, diagnostics


def _delay_stats(items: list[dict[str, Any]]) -> dict[str, Any]:
    delays = [int(row.get("entry_delay_bars", 0)) for row in items]
    return {"triggered_or_delayed_count": int(sum(delay > 0 for delay in delays)), "delay_distribution": {str(delay): int(delays.count(delay)) for delay in sorted(set(delays))}, "mean_delay_bars": float(np.mean(delays)) if delays else 0.0, "max_delay_bars": max(delays) if delays else 0}


def run(*, combo_path: Path = COMBO_DEFAULT, save_path: Path = SAVE_DEFAULT) -> dict[str, Any]:
    raw_base, raw_stress = _build_events(combo_path, EXTENSION_MIX)
    core, core_diag = apply_window(raw_base, OVERLAY)
    core_stress, stress_diag = apply_window(raw_stress, OVERLAY)
    core.sort(key=lambda row: _ts(row["signal_time"]))
    core_stress.sort(key=lambda row: _ts(row["signal_time"]))
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    boundaries = _periods(core)
    state_cache = {_key(row): _state_series(row, frames[str(row["symbol"])], 12) for row in raw_base}
    policies: list[dict[str, Any]] = []
    for policy in POLICIES:
        candidate_items: list[dict[str, Any]] = []
        candidate_stress_items: list[dict[str, Any]] = []
        diag_items: list[dict[str, Any]] = []
        for row in raw_base:
            changed, diag = _conditional_row(row, frames[str(row["symbol"])], state_cache.get(_key(row), {}), policy, stress=False)
            if changed is not None:
                candidate_items.append(changed)
            diag_items.append(diag)
        for row in raw_stress:
            changed, _diag = _conditional_row(row, frames[str(row["symbol"])], state_cache.get(_key(row), {}), policy, stress=True)
            if changed is not None:
                candidate_stress_items.append(changed)
        candidate, scheduler_diag = apply_window(candidate_items, OVERLAY)
        candidate_stress, scheduler_stress_diag = apply_window(candidate_stress_items, OVERLAY)
        candidate.sort(key=lambda row: _ts(row["signal_time"]))
        candidate_stress.sort(key=lambda row: _ts(row["signal_time"]))
        policies.append({
            **policy,
            "summary": _summary_windows(candidate, boundaries),
            "stress": _summary(candidate_stress),
            "comparison_vs_core": _comparison(core, candidate, raw_base),
            "timing": _delay_stats(candidate),
            "trigger_diagnostics": {"raw_trigger_count": int(sum(item["triggered"] for item in diag_items)), "timeout_fallback_count": int(sum(item["timeout_fallback"] for item in diag_items)), "raw_rows": len(diag_items)},
            "scheduler": {"accepted": len(candidate), "skipped_global_pause": int(scheduler_diag["skipped_trades"]), "stress_accepted": len(candidate_stress), "stress_skipped_global_pause": int(scheduler_stress_diag["skipped_trades"])},
        })
    report: dict[str, Any] = {
        "schema_version": "long_50k_conditional_entry_timing_v1",
        "report": "LONG_50K_CONDITIONAL_ENTRY_TIMING",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "side": "LONG",
        "short_scope": "EXCLUDED",
        "source": {"reference_report": REFERENCE_REPORT, "combo_report": str(combo_path.relative_to(ROOT)).replace("\\", "/"), "extension_mix": EXTENSION_MIX},
        "contract": {"signal_frozen": True, "signal_candle": "closed N", "baseline_entry": "N+5 open", "decision_information": "closed candles through candidate_entry-1 only", "execution": "next open", "exit_calendar": "original core exit index held fixed for paired diagnostic", "cost_and_overlay": OVERLAY.__dict__, "stress_separate": True, "future_path_labels_used": False},
        "reference_core": {"summary": _summary_windows(core, boundaries), "stress": _summary(core_stress), "raw_input": len(raw_base), "accepted": len(core), "skipped": int(core_diag["skipped_trades"]), "stress_skipped": int(stress_diag["skipped_trades"])},
        "policies": policies,
        "decision": {"status": "RESEARCH_MORE", "rule": "A timing policy is not accepted from full-sample gain alone; require train/lockbox repeatability, no skipped-winner damage, stress non-deterioration and a re-run with its own exit profile.", "core_69k_untouched": True},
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
    core = report["reference_core"]["summary"]["full"]
    print("CORE", "n", core["trade_count"], "full", round(core["net_return_bps"], 2))
    for item in report["policies"]:
        c = item["comparison_vs_core"]
        print(item["name"], "n", item["summary"]["full"]["trade_count"], "full", round(item["summary"]["full"]["net_return_bps"], 2), "delta", round(c["full_net_delta_bps"], 2), "delay", item["timing"]["triggered_or_delayed_count"], "lock", round(item["summary"]["lockbox"]["net_return_bps"], 2))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
