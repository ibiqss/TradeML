# -*- coding: utf-8 -*-
"""SOL-only deep pass for the sideways absorption LONG sleeve.

The broad coin scan found no SOL override that passed every gate.  This lab
now tests a small, pre-registered *mechanism* neighbourhood rather than
continuing to tune numeric thresholds: MSS with/without delta confirmation,
VWAP reclaim confirmation, session scope, reclaim strength, source zone and
fixed exit horizon.  The shared candidate remains frozen and every shortlisted
variant receives the same causal shifted/WF/MC/stress controls.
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
from analysis.strategy_factory.sideways_absorption_5m_coin_adaptation_lab import (  # noqa: E402
    _clip_events,
    _hourly,
    _independent_replay,
    _periods,
    _random_p90,
)
from analysis.strategy_factory.sideways_absorption_5m_shadow_readiness import _runtime_frame  # noqa: E402


SYMBOL = "SOL"
SOURCE_SHIFTS = (-2, -1, 1, 2)
OUT_JSON = Path("analysis/reports/sol_sideways_long_deep_lab.json")
OUT_MD = Path("analysis/reports/sol_sideways_long_deep_lab.md")
BASELINE_NAME = "shared_base_sideways_loose_src03_mss_delta05_nonasia_c55_W2_H12"

# Pre-registered, bounded mechanism grid.  Regime is deliberately kept at
# sideways_loose here: the question is which SOL trigger/zone mechanics work
# inside the already-defined horizontal regime, not whether SOL is trending.
HYPOTHESES: tuple[dict[str, Any], ...] = tuple(
    {
        "name": (
            f"{source}_{trigger}_{session}_src{int(src * 100):02d}_"
            f"c{int(close_loc * 100):02d}_W{window}_H{horizon}"
        ),
        "source": source,
        "regime": "sideways_loose",
        "source_delta_abs": src,
        "trigger_family": trigger,
        "session_scope": session,
        "close_location_min": close_loc,
        "window_hours": window,
        "horizon_hours": horizon,
    }
    for source in ("base", "lower20")
    for trigger in ("mss", "mss_delta03", "mss_delta05", "vwap_delta05")
    for session in ("non_asia", "us_only")
    for src in (0.03, 0.04)
    for close_loc in (0.50, 0.55)
    for window in (1, 2)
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


def _source(hourly: pd.DataFrame, spec: dict[str, Any]) -> pd.Series:
    low20 = (hourly["low"] < hourly["low20_prev"]) & (hourly["close"] > hourly["low20_prev"])
    low50 = (hourly["low"] < hourly["low50_prev"]) & (hourly["close"] > hourly["low50_prev"])
    prev = (hourly["low"] < hourly["prev_low"]) & (hourly["close"] > hourly["prev_low"])
    reclaim = low20 if spec["source"] == "lower20" else (low20 | low50 | prev)
    session = hourly["session"] != "Asia" if spec["session_scope"] == "non_asia" else hourly["session"] == "US"
    return (
        session
        & (hourly["agg_large_sell_quote_10k"] > hourly["sell_p90_10k_240"])
        & (hourly["large_delta_ratio_10k"] < -float(spec["source_delta_abs"]))
        & reclaim
        & (hourly["close_location"] >= float(spec["close_location_min"]))
        & hourly["sideways_loose"]
    ).fillna(False).astype(bool)


def _events(hourly: pd.DataFrame, frame: pd.DataFrame, source: pd.Series, spec: dict[str, Any]) -> pd.DatetimeIndex:
    close = pd.to_numeric(frame["close"], errors="coerce")
    high = pd.to_numeric(frame["high"], errors="coerce")
    delta = pd.to_numeric(frame["delta_ratio"], errors="coerce")
    volume = pd.to_numeric(frame["volume"], errors="coerce")
    vwap12 = (close * volume).rolling(12, min_periods=4).sum() / volume.rolling(12, min_periods=4).sum().replace(0.0, np.nan)
    mss = close > high.rolling(3, min_periods=3).max().shift(1)
    vwap_reclaim = (close > vwap12) & (close.shift(1) <= vwap12.shift(1))
    family = spec["trigger_family"]
    if family == "mss":
        trigger = mss
    elif family == "mss_delta03":
        trigger = mss & (delta >= 0.03)
    elif family == "mss_delta05":
        trigger = mss & (delta >= 0.05)
    elif family == "vwap_delta05":
        trigger = vwap_reclaim & (delta >= 0.05)
    else:
        raise ValueError(family)
    trigger = trigger.fillna(False)
    candidates: list[pd.Timestamp] = []
    for signal_time in hourly.index[source.reindex(hourly.index).fillna(False).astype(bool)]:
        left = pd.Timestamp(signal_time) + pd.Timedelta(hours=1)
        right = left + pd.Timedelta(hours=int(spec["window_hours"]))
        hits = trigger.loc[(trigger.index >= left) & (trigger.index < right)]
        if hits.any():
            candidates.append(pd.Timestamp(hits.index[hits.to_numpy().argmax()]))
    chosen: list[pd.Timestamp] = []
    last_exit: pd.Timestamp | None = None
    horizon = pd.Timedelta(hours=int(spec["horizon_hours"]))
    for event in sorted(set(candidates)):
        entry = event + pd.Timedelta(minutes=5)
        exit_time = entry + horizon
        if last_exit is not None and entry <= last_exit:
            continue
        if exit_time > frame.index.max():
            continue
        chosen.append(event)
        last_exit = exit_time
    return pd.DatetimeIndex(chosen)


def _pnl(frame: pd.DataFrame, events: pd.DatetimeIndex, horizon_hours: int) -> pd.Series:
    cfg = EventStudyConfig(horizon=int(horizon_hours) * 12, side="LONG", cost_model="dynamic", random_runs=0)
    values = pnl_for_events(frame, events, cfg)
    return pd.Series(values, index=events[: len(values)], dtype=float)


def _controls(frame: pd.DataFrame, hourly: pd.DataFrame, spec: dict[str, Any], events: pd.DatetimeIndex) -> dict[str, Any]:
    end = pd.Timestamp(frame.index.max())
    start = end - pd.Timedelta(days=180)
    recent = _pnl(frame, events, int(spec["horizon_hours"]))
    recent = recent[recent.index >= start]
    source = _source(hourly, spec)
    shifted: dict[str, Any] = {}
    for shift in SOURCE_SHIFTS:
        shifted_events = _clip_events(frame, _events(hourly, frame, source.shift(shift).fillna(False), spec), int(spec["horizon_hours"]))
        shifted_pnl = _pnl(frame, shifted_events, int(spec["horizon_hours"]))
        shifted[str(shift)] = summarize_pnl(shifted_pnl[shifted_pnl.index >= start].to_numpy(dtype=float))
    total = float(recent.sum()) if len(recent) else -1e18
    random_p90 = _random_p90(frame, len(recent), int(spec["horizon_hours"]), start, 20260811)
    stress = _scenario_stress(recent)
    stress30 = stress.get("rows", [{}])[-1].get("total_pnl_bps") if stress.get("rows") else None
    return {
        "real_180": summarize_pnl(recent.to_numpy(dtype=float)),
        "shifted": shifted,
        "better_shifted": [k for k, v in shifted.items() if (v.get("total_pnl_bps") or -1e18) >= total],
        "random_p90_sum": random_p90,
        "random_p90_beaten": bool(random_p90 is not None and total > float(random_p90)),
        "walk_forward": _walk_forward(recent, windows=6),
        "monte_carlo": _monte_carlo(recent, runs=500, seed=20260811),
        "scenario_stress": stress,
        "stress30_bps": stress30,
    }


def _gate(periods: dict[str, Any], controls: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "last120_positive": (periods["last120"].get("total_pnl_bps") or -1e18) > 0,
        "last54_positive": (periods["last54"].get("total_pnl_bps") or -1e18) > 0,
        "stress30_positive": (controls.get("stress30_bps") or -1e18) > 0,
        "no_source_shifted_better": not controls.get("better_shifted"),
        "random_p90_beaten": bool(controls.get("random_p90_beaten")),
        "walk_forward_pass": controls.get("walk_forward", {}).get("status") == "PASS",
        "monte_carlo_pass": controls.get("monte_carlo", {}).get("status") == "PASS",
    }
    return {"checks": checks, "passed": int(sum(checks.values())), "all_pass": bool(all(checks.values())), "sample_warning": int(periods["last180"].get("trades") or 0) < 8}


def _score(periods: dict[str, Any]) -> tuple[float, float, float]:
    return tuple(float(periods[key].get("total_pnl_bps") or -1e18) for key in ("last54", "last120", "last180"))


def main() -> None:
    frame, flow_end = _runtime_frame(SYMBOL)
    hourly = _hourly(frame)
    rows: list[dict[str, Any]] = []
    for spec in HYPOTHESES:
        events = _clip_events(frame, _events(hourly, frame, _source(hourly, spec), spec), int(spec["horizon_hours"]))
        pnl = _pnl(frame, events, int(spec["horizon_hours"]))
        rows.append({**spec, "events": len(events), "periods": _periods(pnl, pd.Timestamp(frame.index.max()))})

    ranked = sorted(rows, key=lambda row: _score(row["periods"]), reverse=True)
    recent_positive = [
        row for row in ranked
        if (row["periods"]["last120"].get("total_pnl_bps") or -1e18) > 0
        and (row["periods"]["last54"].get("total_pnl_bps") or -1e18) > 0
    ]
    # Keep mechanism diversity in the controls.  Without this, a two-trade
    # US/VWAP cluster can displace the 16-trade MSS family purely by recent
    # ranking.  Four representatives per trigger family is still bounded.
    shortlist: list[dict[str, Any]] = []
    for family in ("mss", "mss_delta03", "mss_delta05", "vwap_delta05"):
        shortlist.extend([row for row in recent_positive if row["trigger_family"] == family][:4])
    seen: set[str] = set()
    shortlist = [row for row in shortlist if not (row["name"] in seen or seen.add(row["name"]))]
    baseline = next(
        row for row in rows
        if row["source"] == "base" and row["trigger_family"] == "mss_delta05" and row["session_scope"] == "non_asia"
        and row["source_delta_abs"] == 0.03 and row["close_location_min"] == 0.55 and row["window_hours"] == 2 and row["horizon_hours"] == 12
    )
    if not any(row["name"] == baseline["name"] for row in shortlist):
        shortlist.append(baseline)

    controlled: list[dict[str, Any]] = []
    for row in shortlist:
        spec = {key: row[key] for key in ("source", "regime", "source_delta_abs", "trigger_family", "session_scope", "close_location_min", "window_hours", "horizon_hours")}
        events = _clip_events(frame, _events(hourly, frame, _source(hourly, spec), spec), int(spec["horizon_hours"]))
        periods = _periods(_pnl(frame, events, int(spec["horizon_hours"])), pd.Timestamp(frame.index.max()))
        controls = _controls(frame, hourly, spec, events)
        controlled.append({**row, "events": len(events), "periods": periods, "controls": controls, "gate": _gate(periods, controls)})

    passing = sorted([row for row in controlled if row["gate"]["all_pass"]], key=lambda row: _score(row["periods"]), reverse=True)
    selected = passing[0] if passing else next(row for row in controlled if row["name"] == baseline["name"])
    selected_spec = {key: selected[key] for key in ("source", "regime", "source_delta_abs", "trigger_family", "session_scope", "close_location_min", "window_hours", "horizon_hours")}
    selected_events = _clip_events(frame, _events(hourly, frame, _source(hourly, selected_spec), selected_spec), int(selected_spec["horizon_hours"]))
    independent = _independent_replay(frame, selected_events, int(selected_spec["horizon_hours"]))
    report = {
        "schema_version": "sol_sideways_long_deep_lab_v1",
        "research_only": True,
        "live_promotion": False,
        "shared_primary_frozen": True,
        "symbol": SYMBOL,
        "flow_archive_end": flow_end,
        "frame_end": frame.index.max(),
        "pre_registered_grid": {"hypothesis_count": len(HYPOTHESES), "trigger_family": ["mss", "mss_delta03", "mss_delta05", "vwap_delta05"], "session_scope": ["non_asia", "us_only"], "source": ["base", "lower20"], "source_delta_abs": [0.03, 0.04], "close_location_min": [0.50, 0.55], "window_hours": [1, 2], "horizon_hours": [8, 12, 16]},
        "stage_results": _safe(rows),
        "controlled_shortlist": _safe(controlled),
        "selected": _safe(selected),
        "independent_engine_replay": _safe(independent),
        "decision": "SOL_SHARED_PRIMARY_FROZEN_NO_COIN_OVERRIDE" if not passing else "SOL_COIN_CHALLENGER_RESEARCH_ONLY",
        "notes": [
            "The lab changes mechanism confirmation and session scope, not only numeric thresholds.",
            "Trade count is uncertainty metadata, not an automatic rejection; sample_warning is reported separately.",
            "No live config, approved strategy, or shadow registry entry was changed.",
        ],
    }
    OUT_JSON.write_text(json.dumps(_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    p = selected["periods"]
    lines = [
        "# SOL Sideways LONG — Deep Mechanism Scan",
        "",
        "| Selected | 180d | 120d | 54d | Gate | Independent |",
        "|---|---:|---:|---:|---:|---|",
        f"| `{selected['name']}` | {p['last180'].get('total_pnl_bps') or 0:.0f}/{p['last180'].get('trades') or 0} | {p['last120'].get('total_pnl_bps') or 0:.0f} | {p['last54'].get('total_pnl_bps') or 0:.0f} | {selected['gate']['passed']}/7 ({'PASS' if selected['gate']['all_pass'] else 'fallback'}) | {independent.get('status')} / {independent.get('base_difference_bps', '-') }bps |",
        "",
        "Karar: `" + report["decision"] + "`",
        "",
        "Ayrıntılı shortlist ve tüm kontrol çıktıları JSON dosyasındadır.",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved {OUT_JSON}")
    print(f"saved {OUT_MD}")
    print(selected["name"], selected["gate"], selected["periods"]["last180"], selected["periods"]["last120"], selected["periods"]["last54"], independent)


if __name__ == "__main__":
    main()
