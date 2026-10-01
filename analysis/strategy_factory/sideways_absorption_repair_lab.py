# -*- coding: utf-8 -*-
"""Bounded research lab for repairing the sideways absorption LONG sleeve.

This lab is intentionally not an optimizer.  It compares a small, declared
family of causal confirmation and regime variants around the existing
sell-absorption/reclaim mechanism.  It writes research artifacts only.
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
    event_index,
    pnl_for_events,
    summarize_pnl,
)
from analysis.strategy_factory.sideways_long_lower_band_deep_lab import _regime_features  # noqa: E402
from analysis.strategy_factory.sideways_lower_band_recent_repair_lab import _pnl  # noqa: E402
from analysis.strategy_factory.sniper_timing_diagnostics import _absorption_base_long  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
CONTROL_SHIFTS = (-4, -2, -1, 1, 2, 4)
EXTRA_COST_BPS = 30.0
OUT_JSON = Path("analysis/reports/sideways_absorption_repair_lab_report.json")
OUT_MD = Path("analysis/reports/sideways_absorption_repair_lab_report.md")


HYPOTHESES: tuple[dict[str, Any], ...] = (
    {"name": "baseline_strong_close_lowvol_d2_h12", "family": "strong_close", "regime": "sideways_lowvol", "session": "non_asia", "delay": 2, "horizon": 12},
    {"name": "strong_close_lowvol_d0_h12", "family": "strong_close", "regime": "sideways_lowvol", "session": "non_asia", "delay": 0, "horizon": 12},
    {"name": "strong_close_lowvol_d0_h16", "family": "strong_close", "regime": "sideways_lowvol", "session": "non_asia", "delay": 0, "horizon": 16},
    {"name": "lower20_lowvol_d0_h16", "family": "lower20", "regime": "sideways_lowvol", "session": "non_asia", "delay": 0, "horizon": 16},
    {"name": "lower20_loose_d0_h16", "family": "lower20", "regime": "sideways_loose", "session": "non_asia", "delay": 0, "horizon": 16},
    {"name": "flow_after_lowvol_h16", "family": "flow_after", "regime": "sideways_lowvol", "session": "non_asia", "delay": 0, "horizon": 16},
    {"name": "flow_after_loose_h16", "family": "flow_after", "regime": "sideways_loose", "session": "non_asia", "delay": 0, "horizon": 16},
    {"name": "flow_after_body_lowvol_h16", "family": "flow_after_body", "regime": "sideways_lowvol", "session": "non_asia", "delay": 0, "horizon": 16},
    {"name": "flow_after_quiet_lowvol_h12", "family": "flow_after_quiet", "regime": "sideways_lowvol", "session": "non_asia", "delay": 0, "horizon": 12},
    {"name": "body_reclaim_lowvol_h12", "family": "body_reclaim", "regime": "sideways_lowvol", "session": "non_asia", "delay": 0, "horizon": 12},
    {"name": "strong_close_us_lowvol_h16", "family": "strong_close", "regime": "sideways_lowvol", "session": "US", "delay": 0, "horizon": 16},
    {"name": "lower20_us_lowvol_h16", "family": "lower20", "regime": "sideways_lowvol", "session": "US", "delay": 0, "horizon": 16},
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


def _add_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = _regime_features(frame)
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
    out["body_ratio"] = ((out["close"] - out["open"]) / out["range"].replace(0.0, np.nan)).fillna(0.0)
    out["range_expansion20"] = (
        out["range"] / out["range"].rolling(20, min_periods=5).mean()
    ).replace([np.inf, -np.inf], np.nan)
    return out


def _signal(frame: pd.DataFrame, spec: dict[str, Any]) -> pd.Series:
    base = _absorption_base_long(frame).fillna(False).astype(bool)
    lower20 = (frame["sell_pressure"] & frame["reclaim20"]).fillna(False).astype(bool)
    family = spec["family"]
    if family == "strong_close":
        raw = base & (frame["close_location"] >= 0.65)
    elif family == "lower20":
        raw = lower20
    elif family == "flow_after":
        raw = base.shift(1).fillna(False) & (frame["delta_ratio"] >= 0.0)
    elif family == "flow_after_body":
        raw = (
            base.shift(1).fillna(False)
            & (frame["delta_ratio"] >= 0.0)
            & (frame["close"] > frame["open"])
            & (frame["close_location"] >= 0.55)
        )
    elif family == "flow_after_quiet":
        raw = (
            base.shift(1).fillna(False)
            & (frame["delta_ratio"] >= 0.0)
            & (frame["range_expansion20"] <= 1.35)
        )
    elif family == "body_reclaim":
        raw = (
            base
            & (frame["close_location"] >= 0.60)
            & (frame["close"] > frame["open"])
            & (frame["body_ratio"] >= 0.20)
        )
    else:
        raise ValueError(family)
    if spec["session"] == "US":
        session = frame["session"].eq("US")
    elif spec["session"] == "Europe":
        session = frame["session"].eq("Europe")
    else:
        session = frame["session"].ne("Asia")
    return (raw.shift(int(spec["delay"])).fillna(False) & session & frame[spec["regime"]]).astype(bool)


def _periods(pnl: pd.Series, end: pd.Timestamp) -> dict[str, Any]:
    pnl = pnl.sort_index()
    empty = summarize_pnl(np.array([], dtype=float))
    if pnl.empty:
        return {"full": empty, "last180": empty, "last120": empty, "last54": empty, "may_to_aug": empty}
    return {
        "full": summarize_pnl(pnl.to_numpy(dtype=float)),
        "last180": summarize_pnl(pnl[pnl.index >= end - pd.Timedelta(days=180)].to_numpy(dtype=float)),
        "last120": summarize_pnl(pnl[pnl.index >= end - pd.Timedelta(days=120)].to_numpy(dtype=float)),
        "last54": summarize_pnl(pnl[pnl.index >= end - pd.Timedelta(days=54)].to_numpy(dtype=float)),
        "may_to_aug": summarize_pnl(pnl[pnl.index >= pd.Timestamp("2026-05-01")].to_numpy(dtype=float)),
    }


def _random_p90(frame: pd.DataFrame, events: pd.Index, horizon: int, start: pd.Timestamp, seed: int) -> float | None:
    recent_events = events[events >= start]
    if len(recent_events) == 0:
        return None
    eligible = frame.index[eligible_mask(frame, horizon) & (frame.index >= start)]
    if len(eligible) <= len(recent_events):
        return None
    cfg = EventStudyConfig(horizon=horizon, side="LONG", cost_model="dynamic", random_runs=250, random_seed=seed)
    values = np.asarray(pnl_for_events(frame, eligible, cfg), dtype=float)
    rng = np.random.default_rng(seed)
    totals = [float(values[rng.choice(len(values), size=len(recent_events), replace=False)].sum()) for _ in range(250)]
    return float(np.quantile(totals, 0.90))


def _controls(frames: dict[str, pd.DataFrame], signals: dict[str, pd.Series], horizon: int, end: pd.Timestamp) -> dict[str, Any]:
    start = end - pd.Timedelta(days=180)
    real_parts: list[pd.Series] = []
    shifted_parts: dict[str, list[pd.Series]] = {str(s): [] for s in CONTROL_SHIFTS}
    random_p90: list[float] = []
    for i, symbol in enumerate(SYMBOLS):
        frame = frames[symbol]
        events, pnl = _pnl(frame, signals[symbol], horizon)
        real_parts.append(pnl[pnl.index >= start])
        value = _random_p90(frame, events, horizon, start, 20260811 + i)
        if value is not None:
            random_p90.append(value)
        for shift in CONTROL_SHIFTS:
            _, shifted = _pnl(frame, signals[symbol].shift(shift).fillna(False), horizon)
            shifted_parts[str(shift)].append(shifted[shifted.index >= start])
    real = pd.concat(real_parts).sort_index() if real_parts else pd.Series(dtype=float)
    shifted = {}
    for key, parts in shifted_parts.items():
        series = pd.concat(parts).sort_index() if parts else pd.Series(dtype=float)
        shifted[key] = summarize_pnl(series.to_numpy(dtype=float))
    real_summary = summarize_pnl(real.to_numpy(dtype=float))
    real_total = real_summary.get("total_pnl_bps") or -1e18
    better = [key for key, value in shifted.items() if (value.get("total_pnl_bps") or -1e18) >= real_total]
    stress = _scenario_stress(real)
    stress30 = stress.get("rows", [{}])[-1].get("total_pnl_bps") if stress.get("rows") else None
    holdout_start = end - pd.Timedelta(days=54)
    holdout = real[real.index >= holdout_start]
    return {
        "real_180": real_summary,
        "last54": summarize_pnl(holdout.to_numpy(dtype=float)),
        "shifted": shifted,
        "better_shifted": better,
        "random_p90_sum": float(sum(random_p90)),
        "random_p90_beaten": real_total > float(sum(random_p90)),
        "walk_forward": _walk_forward(real, windows=6),
        "monte_carlo": _monte_carlo(real, runs=500, seed=20260811),
        "scenario_stress": stress,
        "stress30_bps": stress30,
    }


def _gate(row: dict[str, Any]) -> dict[str, Any]:
    c = row["controls"]
    checks = {
        "min_180_events_15": row["periods"]["last180"]["trades"] >= 15,
        "last120_positive": (row["periods"]["last120"]["total_pnl_bps"] or -1e18) > 0,
        "last54_positive": (row["periods"]["last54"]["total_pnl_bps"] or -1e18) > 0,
        "stress30_positive": (c["stress30_bps"] or -1e18) > 0,
        "no_shifted_better": not c["better_shifted"],
        "random_p90_beaten": bool(c["random_p90_beaten"]),
        "walk_forward_pass": c["walk_forward"].get("status") == "PASS",
        "monte_carlo_pass": c["monte_carlo"].get("status") == "PASS",
    }
    return {"checks": checks, "passed": int(sum(checks.values())), "all_pass": bool(all(checks.values()))}


def main() -> None:
    frames = {symbol: _add_features(build_asset_frame(symbol)) for symbol in SYMBOLS}
    end = max(frame.index.max() for frame in frames.values())
    rows: list[dict[str, Any]] = []
    for spec in HYPOTHESES:
        signals = {symbol: _signal(frame, spec) for symbol, frame in frames.items()}
        chunks: list[pd.Series] = []
        per_coin: dict[str, Any] = {}
        for symbol, frame in frames.items():
            events, pnl = _pnl(frame, signals[symbol], int(spec["horizon"]))
            chunks.append(pnl)
            per_coin[symbol] = {"events": int(len(events)), **_periods(pnl, frame.index.max())}
        pooled = pd.concat(chunks).sort_index() if chunks else pd.Series(dtype=float)
        row = {**spec, "periods": _periods(pooled, end), "per_coin": per_coin}
        row["controls"] = _controls(frames, signals, int(spec["horizon"]), end)
        row["gate"] = _gate(row)
        rows.append(row)
    rows.sort(key=lambda row: ((row["periods"]["last120"].get("total_pnl_bps") or -1e18), (row["periods"]["last180"].get("total_pnl_bps") or -1e18)), reverse=True)
    report = {
        "schema_version": "sideways_absorption_repair_lab_v1",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "blueprint_id": "sideways_absorption_repair_long_2026",
        "data_window": {symbol: {"start": str(frame.index.min()), "end": str(frame.index.max())} for symbol, frame in frames.items()},
        "hypothesis_count": len(HYPOTHESES),
        "results": _safe(rows),
        "decision": "RESEARCH_MORE_NO_LIVE_CANDIDATE",
        "notes": [
            "The matrix is bounded and declared before evaluation; it is not a parameter optimizer.",
            "Trade count is not an automatic rejection, but fewer than 15 non-overlapping 180d events fail this repair gate.",
            "No live config, approved strategy, or strategy candidate was written.",
        ],
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Sideways Absorption LONG — Repair Lab",
        "",
        "Sınırlı mekanizma matrisi: güçlü kapanış, alt-band sweep/reclaim, sonraki mum pozitif akış ve gövde teyidi.",
        "",
        "| Hipotez | 180d | 120d | 54d | PF180 | Shift | WF | MC | Stress30 | Gate |",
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
    for row in rows:
        p = row["periods"]; c = row["controls"]
        print(row["name"], "180", p["last180"], "120", p["last120"], "54", p["last54"], "shift", c["better_shifted"], "WF", c["walk_forward"].get("status"), "MC", c["monte_carlo"].get("status"))


if __name__ == "__main__":
    main()
