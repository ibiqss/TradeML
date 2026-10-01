# -*- coding: utf-8 -*-
"""Final SOL sideways-LONG mechanism test: OI capitulation + flow recovery.

This is intentionally a separate, research-only lab.  The available Binance
open-interest archive is approximately 30 days, so this report never presents
the OI result as a 180-day validation.  It is a last challenger test before
falling back to the shared absorption/MSS candidate.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.absorption_portfolio_validation import (  # noqa: E402
    _monte_carlo,
    _scenario_stress,
    _walk_forward,
)
from analysis.strategy_factory.event_study_core import (  # noqa: E402
    EventStudyConfig,
    eligible_mask,
    pnl_for_events,
    summarize_pnl,
)
from analysis.strategy_factory.sol_sideways_long_deep_lab import (  # noqa: E402
    _events as _common_events,
    _source as _common_source,
)
from analysis.strategy_factory.sideways_absorption_5m_coin_adaptation_lab import (  # noqa: E402
    _hourly,
    _independent_replay,
    _random_p90,
)
from analysis.strategy_factory.sideways_absorption_5m_shadow_readiness import _runtime_frame  # noqa: E402


SYMBOL = "SOL"
SOURCE_SHIFTS = (-2, -1, 1, 2)
OI_DAYS = 30
OUT_JSON = Path("analysis/reports/sol_sideways_oi_cvd_deep_lab.json")
OUT_MD = Path("analysis/reports/sol_sideways_oi_cvd_deep_lab.md")

HYPOTHESES: tuple[dict[str, Any], ...] = tuple(
    {
        "name": f"oi{int(oi_drop * 100):02d}_{cvd_mode}_{trigger}_{window}_H{horizon}",
        "oi_drop": oi_drop,
        "cvd_mode": cvd_mode,
        "trigger_family": trigger,
        "window": window,
        "horizon_hours": horizon,
    }
    for oi_drop in (0.005, 0.01, 0.02)
    for cvd_mode in ("soft", "strong")
    for trigger in ("mss", "mss_delta03")
    for window in ((2, 4), (3, 5))
    for horizon in (8, 12, 16)
)


def _safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        item = float(value)
        return item if np.isfinite(item) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    return value


def _attach_oi(hourly: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    oi_path = ROOT / "data" / "futures_context" / "SOLUSDT_open_interest_5m.parquet"
    oi = pd.read_parquet(oi_path)
    oi["timestamp"] = pd.to_datetime(oi["timestamp"], errors="coerce")
    oi = oi.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    series = pd.to_numeric(oi["sum_open_interest"], errors="coerce").reindex(hourly.index, method="ffill")
    out = hourly.copy()
    out["oi"] = series
    out["oi_change_1h"] = out["oi"].pct_change(1)
    out["oi_change_3h"] = out["oi"].pct_change(3)
    return out, pd.Timestamp(oi.index.min()), pd.Timestamp(oi.index.max())


def _source(hourly: pd.DataFrame, spec: dict[str, Any]) -> pd.Series:
    # A horizontal regime plus a sharp sell-side shock, OI capitulation and a
    # futures-flow recovery.  Spot CVD is not available in this archive, so
    # large-trade delta is explicitly labelled as a futures-flow proxy.
    shock = (
        (hourly["close"].pct_change() <= -0.8 * (hourly["atr14"] / hourly["close"]))
        | (hourly["low"] < hourly["low20_prev"])
    )
    oi_drop = (hourly["oi_change_1h"] <= -float(spec["oi_drop"])) | (hourly["oi_change_3h"] <= -float(spec["oi_drop"]) * 1.5)
    flow = pd.to_numeric(hourly["large_delta_ratio_10k"], errors="coerce")
    prior_flow = flow.rolling(3, min_periods=3).sum().shift(1)
    if spec["cvd_mode"] == "soft":
        flow_recovery = (prior_flow <= -0.04) & (flow >= -0.01)
    else:
        flow_recovery = (prior_flow <= -0.06) & (flow >= 0.0)
    return (
        (hourly["session"] != "Asia")
        & hourly["sideways_loose"]
        & shock.fillna(False)
        & oi_drop.fillna(False)
        & flow_recovery.fillna(False)
    ).fillna(False).astype(bool)


def _events(hourly: pd.DataFrame, frame: pd.DataFrame, source: pd.Series, spec: dict[str, Any]) -> pd.DatetimeIndex:
    close = pd.to_numeric(frame["close"], errors="coerce")
    high = pd.to_numeric(frame["high"], errors="coerce")
    delta = pd.to_numeric(frame["delta_ratio"], errors="coerce")
    mss = close > high.rolling(3, min_periods=3).max().shift(1)
    trigger = mss if spec["trigger_family"] == "mss" else (mss & (delta >= 0.03))
    trigger = trigger.fillna(False)
    candidates: list[pd.Timestamp] = []
    for signal_time in hourly.index[source.reindex(hourly.index).fillna(False).astype(bool)]:
        left_hours, right_hours = spec["window"]
        view = trigger.loc[
            (trigger.index >= pd.Timestamp(signal_time) + pd.Timedelta(hours=left_hours))
            & (trigger.index < pd.Timestamp(signal_time) + pd.Timedelta(hours=right_hours))
        ]
        hits = view.index[view]
        if len(hits):
            candidates.append(pd.Timestamp(hits[0]))
    chosen: list[pd.Timestamp] = []
    last_exit: pd.Timestamp | None = None
    horizon = pd.Timedelta(hours=int(spec["horizon_hours"]))
    for event in sorted(set(candidates)):
        entry = event + pd.Timedelta(minutes=5)
        if last_exit is not None and entry <= last_exit:
            continue
        if entry + horizon > frame.index.max():
            continue
        chosen.append(event)
        last_exit = entry + horizon
    return pd.DatetimeIndex(chosen)


def _pnl(frame: pd.DataFrame, events: pd.DatetimeIndex, horizon_hours: int) -> pd.Series:
    cfg = EventStudyConfig(horizon=int(horizon_hours) * 12, side="LONG", cost_model="dynamic", random_runs=0)
    values = pnl_for_events(frame, events, cfg)
    return pd.Series(values, index=events[: len(values)], dtype=float)


def _clip_oi(frame: pd.DataFrame, events: pd.DatetimeIndex, horizon_hours: int) -> pd.DatetimeIndex:
    end = pd.Timestamp(frame.index.max())
    start = end - pd.Timedelta(days=OI_DAYS)
    horizon = pd.Timedelta(hours=int(horizon_hours))
    return pd.DatetimeIndex([e for e in events if pd.Timestamp(e) >= start and pd.Timestamp(e) + horizon <= end - pd.Timedelta(minutes=5)])


def _periods(pnl: pd.Series, end: pd.Timestamp) -> dict[str, Any]:
    empty = summarize_pnl(np.array([], dtype=float))
    return {
        "full30": summarize_pnl(pnl.to_numpy(dtype=float)) if len(pnl) else empty,
        "last14": summarize_pnl(pnl[pnl.index >= end - pd.Timedelta(days=14)].to_numpy(dtype=float)) if len(pnl) else empty,
        "last7": summarize_pnl(pnl[pnl.index >= end - pd.Timedelta(days=7)].to_numpy(dtype=float)) if len(pnl) else empty,
    }


def _controls(frame: pd.DataFrame, hourly: pd.DataFrame, spec: dict[str, Any], events: pd.DatetimeIndex) -> dict[str, Any]:
    end = pd.Timestamp(frame.index.max())
    start = end - pd.Timedelta(days=OI_DAYS)
    recent = _pnl(frame, events, int(spec["horizon_hours"]))
    recent = recent[recent.index >= start]
    source = _source(hourly, spec)
    shifted: dict[str, Any] = {}
    for shift in SOURCE_SHIFTS:
        shifted_events = _clip_oi(frame, _events(hourly, frame, source.shift(shift).fillna(False), spec), int(spec["horizon_hours"]))
        shifted_pnl = _pnl(frame, shifted_events, int(spec["horizon_hours"]))
        shifted[str(shift)] = summarize_pnl(shifted_pnl[shifted_pnl.index >= start].to_numpy(dtype=float))
    total = float(recent.sum()) if len(recent) else -1e18
    random_p90 = _random_p90(frame, len(recent), int(spec["horizon_hours"]), start, 20260811)
    stress = _scenario_stress(recent)
    stress_bps = stress.get("rows", [{}])[-1].get("total_pnl_bps") if stress.get("rows") else None
    wf = _walk_forward(recent, windows=3)
    return {
        "real30": summarize_pnl(recent.to_numpy(dtype=float)),
        "shifted": shifted,
        "better_shifted": [k for k, v in shifted.items() if (v.get("total_pnl_bps") or -1e18) >= total],
        "random_p90_sum": random_p90,
        "random_p90_beaten": bool(random_p90 is not None and total > float(random_p90)),
        "walk_forward": wf,
        "monte_carlo": _monte_carlo(recent, runs=500, seed=20260811),
        "scenario_stress": stress,
        "stress_bps": stress_bps,
    }


def _gate(periods: dict[str, Any], controls: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "last14_positive": (periods["last14"].get("total_pnl_bps") or -1e18) > 0,
        "last7_positive": (periods["last7"].get("total_pnl_bps") or -1e18) > 0,
        "stress_positive": (controls.get("stress_bps") or -1e18) > 0,
        "no_source_shifted_better": not controls.get("better_shifted"),
        "random_p90_beaten": bool(controls.get("random_p90_beaten")),
        "walk_forward_pass": controls.get("walk_forward", {}).get("status") == "PASS",
        "monte_carlo_pass": controls.get("monte_carlo", {}).get("status") == "PASS",
    }
    return {"checks": checks, "passed": int(sum(checks.values())), "all_pass": bool(all(checks.values())), "sample_warning": int(periods["full30"].get("trades") or 0) < 4}


def _common_baseline(hourly: pd.DataFrame, frame: pd.DataFrame) -> pd.DatetimeIndex:
    spec = {"source": "base", "regime": "sideways_loose", "source_delta_abs": 0.03, "trigger_family": "mss_delta05", "session_scope": "non_asia", "close_location_min": 0.55, "window_hours": 2, "horizon_hours": 12}
    # The shared source helper has the same source semantics as the live
    # candidate; only its event set is clipped to the OI observation window.
    source = _common_source(hourly, spec)
    common_spec = {"trigger_family": "mss_delta05", "window_hours": 2, "horizon_hours": 12}
    return _clip_oi(frame, _common_events(hourly, frame, source, common_spec), 12)


def main() -> None:
    frame, flow_end = _runtime_frame(SYMBOL)
    hourly, oi_start, oi_end = _attach_oi(_hourly(frame))
    rows: list[dict[str, Any]] = []
    for spec in HYPOTHESES:
        events = _clip_oi(frame, _events(hourly, frame, _source(hourly, spec), spec), int(spec["horizon_hours"]))
        pnl = _pnl(frame, events, int(spec["horizon_hours"]))
        rows.append({**spec, "events": len(events), "periods": _periods(pnl, pd.Timestamp(frame.index.max()))})

    ranked = sorted(rows, key=lambda row: (float(row["periods"]["last7"].get("total_pnl_bps") or -1e18), float(row["periods"]["last14"].get("total_pnl_bps") or -1e18)), reverse=True)
    shortlist = ranked[:12]
    controlled: list[dict[str, Any]] = []
    for row in shortlist:
        spec = {key: row[key] for key in ("oi_drop", "cvd_mode", "trigger_family", "window", "horizon_hours")}
        events = _clip_oi(frame, _events(hourly, frame, _source(hourly, spec), spec), int(spec["horizon_hours"]))
        pnl = _pnl(frame, events, int(spec["horizon_hours"]))
        periods = _periods(pnl, pd.Timestamp(frame.index.max()))
        controls = _controls(frame, hourly, spec, events)
        controlled.append({**row, "events": len(events), "periods": periods, "controls": controls, "gate": _gate(periods, controls)})

    passing = sorted([r for r in controlled if r["gate"]["all_pass"]], key=lambda r: float(r["periods"]["last14"].get("total_pnl_bps") or -1e18), reverse=True)
    baseline_events = _common_baseline(hourly, frame)
    if passing:
        selected = passing[0]
        selected_spec = {key: selected[key] for key in ("oi_drop", "cvd_mode", "trigger_family", "window", "horizon_hours")}
        selected_events = _clip_oi(frame, _events(hourly, frame, _source(hourly, selected_spec), selected_spec), int(selected_spec["horizon_hours"]))
        decision = "SOL_OI_CVD_CHALLENGER_RESEARCH_ONLY"
    else:
        selected = {"name": "shared_baseline_fallback", "events": len(baseline_events), "periods": _periods(_pnl(frame, baseline_events, 12), pd.Timestamp(frame.index.max())), "gate": {"all_pass": False, "reason": "OI_CVD_no_variant_passed"}}
        selected_events = baseline_events
        decision = "SOL_SHARED_PRIMARY_FALLBACK_AFTER_OI_CVD"
    independent = _independent_replay(frame, selected_events, 12 if not passing else int(selected["horizon_hours"]))
    report = {
        "schema_version": "sol_sideways_oi_cvd_deep_lab_v1",
        "research_only": True,
        "live_promotion": False,
        "shared_primary_frozen": True,
        "symbol": SYMBOL,
        "flow_archive_end": flow_end,
        "oi_archive_start": oi_start,
        "oi_archive_end": oi_end,
        "oi_observation_days": OI_DAYS,
        "spot_cvd_available": False,
        "pre_registered_grid": {"hypothesis_count": len(HYPOTHESES), "oi_drop": [0.005, 0.01, 0.02], "cvd_mode": ["soft", "strong"], "trigger_family": ["mss", "mss_delta03"], "window": [[2, 4], [3, 5]], "horizon_hours": [8, 12, 16]},
        "stage_results": _safe(rows),
        "controlled_shortlist": _safe(controlled),
        "selected": _safe(selected),
        "shared_baseline_oi_window_events": len(baseline_events),
        "independent_engine_replay": _safe(independent),
        "decision": decision,
        "notes": [
            "OI is available only for roughly 30 days; this cannot replace the 180-day validation gate.",
            "Spot CVD is not present in the local archive; large-trade futures delta is used only as an explicitly labelled proxy.",
            "A passing OI/CVD variant would still require a longer OI backfill before shadow promotion.",
            "No live config, approved strategy, or registry entry was changed.",
        ],
    }
    OUT_JSON.write_text(json.dumps(_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    p = selected["periods"]
    lines = [
        "# SOL Sideways LONG — OI Capitulation / Flow-Recovery Test",
        "",
        f"OI arşivi: `{oi_start}` → `{oi_end}` (~{OI_DAYS} gün); spot CVD: mevcut değil.",
        "",
        "| Seçim | 30d | 14d | 7d | Gate | Independent |",
        "|---|---:|---:|---:|---:|---|",
        f"| `{selected['name']}` | {p.get('full30', {}).get('total_pnl_bps') or 0:.0f}/{p.get('full30', {}).get('trades') or selected.get('events', 0)} | {p.get('last14', {}).get('total_pnl_bps') or 0:.0f} | {p.get('last7', {}).get('total_pnl_bps') or 0:.0f} | {'PASS' if selected.get('gate', {}).get('all_pass') else 'FALLBACK'} | {independent.get('status')} |",
        "",
        f"Karar: `{decision}`",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved {OUT_JSON}")
    print(f"saved {OUT_MD}")
    print(decision, selected, independent)


if __name__ == "__main__":
    main()
