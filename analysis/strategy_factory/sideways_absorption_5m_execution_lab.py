# -*- coding: utf-8 -*-
"""Causal 1h-zone -> 5m-trigger research for sideways LONG absorption.

The source 1h candle is closed before the 5m execution window starts.  This
lab is deliberately bounded and research-only; it never writes live configs.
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
from analysis.strategy_factory.cross_asset_sniper_validation import build_asset_frame  # noqa: E402
from analysis.strategy_factory.event_study_core import (  # noqa: E402
    EventStudyConfig,
    eligible_mask,
    pnl_for_events,
    summarize_pnl,
)
from analysis.strategy_factory.sideways_long_lower_band_deep_lab import _regime_features  # noqa: E402
from analysis.strategy_factory.sideways_recommendation_lab import _load  # noqa: E402
from analysis.strategy_factory.sniper_timing_diagnostics import _absorption_base_long  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
SOURCE_SHIFTS = (-2, -1, 1, 2)
OUT_JSON = Path("analysis/reports/sideways_absorption_5m_execution_lab_report.json")
OUT_MD = Path("analysis/reports/sideways_absorption_5m_execution_lab_report.md")

HYPOTHESES: tuple[dict[str, Any], ...] = tuple(
    {
        "name": f"{source}_{regime}_{trigger}_W{window}_H{horizon}",
        "source": source,
        "regime": regime,
        "trigger": trigger,
        "window_hours": window,
        "horizon_hours": horizon,
    }
    for source in ("base", "lower20")
    for regime in ("sideways_lowvol", "sideways_loose")
    for trigger in ("mss", "mss_delta05", "mss_delta10", "vwap_delta05")
    for window in (1, 2)
    for horizon in (12, 16)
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


def _hourly(symbol: str) -> pd.DataFrame:
    out = _regime_features(build_asset_frame(symbol))
    out["sideways_lowvol"] = (
        (out["efficiency96"] <= 0.35)
        & (out["range_width96"] <= 0.35)
        & (out["atr_rank_240"] <= 0.65)
    ).fillna(False)
    out["sideways_loose"] = (
        (out["efficiency96"] <= 0.35)
        & (out["range_width96"] <= 0.35)
        & (out["atr_rank_240"] <= 0.85)
    ).fillna(False)
    return out


def _five(symbol: str) -> pd.DataFrame:
    out = _load(symbol, "5m")
    out["range"] = (out["high"] - out["low"]).replace(0.0, np.nan)
    volume_sum = out["volume"].rolling(12, min_periods=4).sum().replace(0.0, np.nan)
    out["vwap12"] = (out["close"] * out["volume"]).rolling(12, min_periods=4).sum() / volume_sum
    out["mss_long"] = out["close"] > out["high"].rolling(3, min_periods=3).max().shift(1)
    out["vwap_reclaim"] = (out["close"] > out["vwap12"]) & (out["close"].shift(1) <= out["vwap12"].shift(1))
    out["delta_ratio"] = pd.to_numeric(out.get("delta_ratio"), errors="coerce")
    return out.replace([np.inf, -np.inf], np.nan)


def _source(hourly: pd.DataFrame, spec: dict[str, Any]) -> pd.Series:
    if spec["source"] == "base":
        raw = _absorption_base_long(hourly).fillna(False).astype(bool)
    else:
        raw = (hourly["sell_pressure"] & hourly["reclaim20"]).fillna(False).astype(bool)
    return (raw & hourly[spec["regime"]]).astype(bool)


def _trigger_events(hourly: pd.DataFrame, five: pd.DataFrame, source: pd.Series, spec: dict[str, Any]) -> pd.DatetimeIndex:
    start_offset = pd.Timedelta(hours=1)
    window = pd.Timedelta(hours=int(spec["window_hours"]))
    candidates: list[pd.Timestamp] = []
    trigger_name = spec["trigger"]
    for signal_time in hourly.index[source.reindex(hourly.index).fillna(False).astype(bool)]:
        left = signal_time + start_offset
        right = left + window
        view = five.loc[(five.index >= left) & (five.index < right)]
        if trigger_name == "mss":
            condition = view["mss_long"]
        elif trigger_name == "mss_delta05":
            condition = view["mss_long"] & (view["delta_ratio"] >= 0.05)
        elif trigger_name == "mss_delta10":
            condition = view["mss_long"] & (view["delta_ratio"] >= 0.10)
        elif trigger_name == "vwap_delta05":
            condition = view["vwap_reclaim"] & (view["delta_ratio"] >= 0.05)
        else:
            raise ValueError(trigger_name)
        hits = view.index[condition.fillna(False)]
        if len(hits):
            candidates.append(pd.Timestamp(hits[0]))
    # one open position per symbol; the trigger itself is a closed 5m candle
    chosen: list[pd.Timestamp] = []
    last_exit: pd.Timestamp | None = None
    horizon = pd.Timedelta(hours=int(spec["horizon_hours"]))
    for trigger_time in sorted(set(candidates)):
        entry_time = trigger_time + pd.Timedelta(minutes=5)
        exit_time = entry_time + horizon
        if last_exit is not None and entry_time <= last_exit:
            continue
        if exit_time > five.index.max():
            continue
        chosen.append(trigger_time)
        last_exit = exit_time
    return pd.DatetimeIndex(chosen)


def _pnl(five: pd.DataFrame, events: pd.Index, horizon_hours: int) -> pd.Series:
    bars = int(horizon_hours) * 12
    cfg = EventStudyConfig(horizon=bars, side="LONG", cost_model="dynamic", random_runs=0)
    values = pnl_for_events(five, events, cfg)
    return pd.Series(values, index=events[: len(values)], dtype=float)


def _periods(pnl: pd.Series, end: pd.Timestamp) -> dict[str, Any]:
    empty = summarize_pnl(np.array([], dtype=float))
    if pnl.empty:
        return {"last180": empty, "last120": empty, "last54": empty, "full": empty}
    return {
        "full": summarize_pnl(pnl.to_numpy(dtype=float)),
        "last180": summarize_pnl(pnl[pnl.index >= end - pd.Timedelta(days=180)].to_numpy(dtype=float)),
        "last120": summarize_pnl(pnl[pnl.index >= end - pd.Timedelta(days=120)].to_numpy(dtype=float)),
        "last54": summarize_pnl(pnl[pnl.index >= end - pd.Timedelta(days=54)].to_numpy(dtype=float)),
    }


def _random_p90(five: pd.DataFrame, n: int, horizon_hours: int, start: pd.Timestamp, seed: int) -> float | None:
    bars = int(horizon_hours) * 12
    eligible = five.index[eligible_mask(five, bars) & (five.index >= start)]
    if n <= 0 or len(eligible) <= n:
        return None
    cfg = EventStudyConfig(horizon=bars, side="LONG", cost_model="dynamic", random_runs=0)
    values = np.asarray(pnl_for_events(five, eligible, cfg), dtype=float)
    rng = np.random.default_rng(seed)
    totals = [float(values[rng.choice(len(values), size=n, replace=False)].sum()) for _ in range(250)]
    return float(np.quantile(totals, 0.90))


def _controls(
    hourly: dict[str, pd.DataFrame],
    five: dict[str, pd.DataFrame],
    sources: dict[str, pd.Series],
    spec: dict[str, Any],
    end: pd.Timestamp,
) -> dict[str, Any]:
    start = end - pd.Timedelta(days=180)
    parts: list[pd.Series] = []
    shifted_parts: dict[str, list[pd.Series]] = {str(s): [] for s in SOURCE_SHIFTS}
    random_p90: list[float] = []
    for i, symbol in enumerate(SYMBOLS):
        source = sources[symbol]
        events = _trigger_events(hourly[symbol], five[symbol], source, spec)
        pnl = _pnl(five[symbol], events, int(spec["horizon_hours"]))
        recent = pnl[pnl.index >= start]
        parts.append(recent)
        value = _random_p90(five[symbol], len(recent), int(spec["horizon_hours"]), start, 20260811 + i)
        if value is not None:
            random_p90.append(value)
        for shift in SOURCE_SHIFTS:
            shifted_events = _trigger_events(hourly[symbol], five[symbol], source.shift(shift).fillna(False), spec)
            shifted_pnl = _pnl(five[symbol], shifted_events, int(spec["horizon_hours"]))
            shifted_parts[str(shift)].append(shifted_pnl[shifted_pnl.index >= start])
    real = pd.concat(parts).sort_index() if parts else pd.Series(dtype=float)
    shifted = {}
    for key, values in shifted_parts.items():
        series = pd.concat(values).sort_index() if values else pd.Series(dtype=float)
        shifted[key] = summarize_pnl(series.to_numpy(dtype=float))
    real_summary = summarize_pnl(real.to_numpy(dtype=float))
    total = real_summary.get("total_pnl_bps") or -1e18
    stress = _scenario_stress(real)
    stress30 = stress.get("rows", [{}])[-1].get("total_pnl_bps") if stress.get("rows") else None
    return {
        "real_180": real_summary,
        "shifted": shifted,
        "better_shifted": [key for key, value in shifted.items() if (value.get("total_pnl_bps") or -1e18) >= total],
        "random_p90_sum": float(sum(random_p90)),
        "random_p90_beaten": total > float(sum(random_p90)),
        "walk_forward": _walk_forward(real, windows=6),
        "monte_carlo": _monte_carlo(real, runs=500, seed=20260811),
        "scenario_stress": stress,
        "stress30_bps": stress30,
    }


def _gate(row: dict[str, Any]) -> dict[str, Any]:
    p = row["periods"]; c = row["controls"]
    checks = {
        "min_180_events_15": p["last180"]["trades"] >= 15,
        "last120_positive": (p["last120"]["total_pnl_bps"] or -1e18) > 0,
        "last54_positive": (p["last54"]["total_pnl_bps"] or -1e18) > 0,
        "stress30_positive": (c["stress30_bps"] or -1e18) > 0,
        "no_source_shifted_better": not c["better_shifted"],
        "random_p90_beaten": bool(c["random_p90_beaten"]),
        "walk_forward_pass": c["walk_forward"].get("status") == "PASS",
        "monte_carlo_pass": c["monte_carlo"].get("status") == "PASS",
    }
    return {"checks": checks, "passed": int(sum(checks.values())), "all_pass": bool(all(checks.values()))}


def main() -> None:
    hourly = {symbol: _hourly(symbol) for symbol in SYMBOLS}
    five = {symbol: _five(symbol) for symbol in SYMBOLS}
    end = max(frame.index.max() for frame in five.values())
    rows: list[dict[str, Any]] = []
    for spec in HYPOTHESES:
        sources = {symbol: _source(hourly[symbol], spec) for symbol in SYMBOLS}
        chunks: list[pd.Series] = []
        per_coin: dict[str, Any] = {}
        for symbol in SYMBOLS:
            events = _trigger_events(hourly[symbol], five[symbol], sources[symbol], spec)
            pnl = _pnl(five[symbol], events, int(spec["horizon_hours"]))
            chunks.append(pnl)
            per_coin[symbol] = {"events": int(len(events)), **_periods(pnl, five[symbol].index.max())}
        pooled = pd.concat(chunks).sort_index() if chunks else pd.Series(dtype=float)
        row = {**spec, "periods": _periods(pooled, end), "per_coin": per_coin}
        row["controls"] = _controls(hourly, five, sources, spec, end)
        row["gate"] = _gate(row)
        rows.append(row)
    rows.sort(key=lambda row: ((row["periods"]["last120"].get("total_pnl_bps") or -1e18), (row["periods"]["last180"].get("total_pnl_bps") or -1e18)), reverse=True)
    report = {
        "schema_version": "sideways_absorption_5m_execution_lab_v1",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "blueprint_id": "sideways_absorption_5m_execution_long_2026",
        "data_window": {symbol: {"hourly_end": str(hourly[symbol].index.max()), "five_min_end": str(five[symbol].index.max())} for symbol in SYMBOLS},
        "hypothesis_count": len(HYPOTHESES),
        "results": _safe(rows),
        "decision": "RESEARCH_MORE_NO_LIVE_CANDIDATE",
        "notes": [
            "The 1h zone is observable before the 5m window; no future 5m bar is used in the trigger.",
            "The source-hour shifted control is reported separately from the 5m trigger timing.",
            "No live config, approved strategy, or strategy candidate was written.",
        ],
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Sideways Absorption LONG — 1H Zone / 5M Execution Lab",
        "",
        "| Hipotez | 180d | 120d | 54d | PF180 | Source shift | WF | MC | Stress30 | Gate |",
        "|---|---:|---:|---:|---:|---|---|---|---:|---:|",
    ]
    for row in rows:
        p = row["periods"]; c = row["controls"]
        lines.append(
            f"| `{row['name']}` | {p['last180']['total_pnl_bps'] or 0:.0f}/{p['last180']['trades']} | {p['last120']['total_pnl_bps'] or 0:.0f} | {p['last54']['total_pnl_bps'] or 0:.0f} | {p['last180']['profit_factor'] or 0:.2f} | {','.join(c['better_shifted']) or 'clean'} | {c['walk_forward'].get('status')} | {c['monte_carlo'].get('status')} | {c['stress30_bps'] or 0:.0f} | {row['gate']['passed']}/8 |"
        )
    lines += ["", "Karar: `RESEARCH_MORE_NO_LIVE_CANDIDATE`", ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved {OUT_JSON}")
    print(f"saved {OUT_MD}")
    for row in rows[:20]:
        p = row["periods"]; c = row["controls"]
        print(row["name"], "180", p["last180"], "120", p["last120"], "54", p["last54"], "shift", c["better_shifted"], "WF", c["walk_forward"].get("status"), "MC", c["monte_carlo"].get("status"))


if __name__ == "__main__":
    main()
