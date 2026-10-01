# -*- coding: utf-8 -*-
"""Focused recent-decay repair lab for the two surviving lower-band traces.

This is research-only.  It deliberately tests a small, predeclared neighbor
set around lower20 and strong-close rather than searching a broad parameter
space.  The current four-month window is reported separately from the older
270-day context so an April outlier cannot hide recent decay.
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
from analysis.strategy_factory.sniper_timing_diagnostics import _absorption_base_long  # noqa: E402
from analysis.strategy_factory.sideways_long_lower_band_deep_lab import _regime_features  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
HORIZONS = (12, 16, 24)
SHIFTS = (-4, -2, -1, 1, 2, 4)
RECENT_DAYS = 270
RECENT_FOUR_MONTHS = pd.Timestamp("2026-05-01")
OUT_JSON = Path("analysis/reports/sideways_lower_band_recent_repair_report.json")
OUT_MD = Path("analysis/reports/sideways_lower_band_recent_repair_report.md")


def _safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    return value


def _greedy_events(frame: pd.DataFrame, signal: pd.Series, horizon: int) -> pd.Index:
    events = event_index(frame, signal.fillna(False).astype(bool), horizon)
    selected: list[pd.Timestamp] = []
    last_exit: pd.Timestamp | None = None
    for ts in events:
        ts = pd.Timestamp(ts)
        if last_exit is not None and ts <= last_exit:
            continue
        selected.append(ts)
        last_exit = ts + pd.Timedelta(hours=horizon)
    return pd.DatetimeIndex(selected)


def _pnl(frame: pd.DataFrame, signal: pd.Series, horizon: int) -> tuple[pd.Index, pd.Series]:
    cfg = EventStudyConfig(horizon=horizon, side="LONG", cost_model="dynamic", random_runs=250, random_seed=20260811)
    events = _greedy_events(frame, signal, horizon)
    values = pnl_for_events(frame, events, cfg)
    events = events[: len(values)]
    return events, pd.Series(values, index=events, dtype=float)


def _stats(pnl: pd.Series, end: pd.Timestamp) -> dict[str, Any]:
    if pnl.empty:
        empty = summarize_pnl(np.array([], dtype=float))
        return {"full": empty, "last270": empty, "last120": empty, "may_to_aug11": empty}
    pnl = pnl.sort_index()
    return {
        "full": summarize_pnl(pnl.to_numpy(dtype=float)),
        "last270": summarize_pnl(pnl[pnl.index >= end - pd.Timedelta(days=RECENT_DAYS)].to_numpy(dtype=float)),
        "last120": summarize_pnl(pnl[pnl.index >= end - pd.Timedelta(days=120)].to_numpy(dtype=float)),
        "may_to_aug11": summarize_pnl(pnl[pnl.index >= RECENT_FOUR_MONTHS].to_numpy(dtype=float)),
    }


def _signal(frame: pd.DataFrame, kind: str, threshold: float, delay: int, regime: str) -> pd.Series:
    mask = frame[regime].fillna(False).astype(bool)
    base = _absorption_base_long(frame).fillna(False).astype(bool)
    lower20 = (frame["sell_pressure"] & frame["reclaim20"]).fillna(False).astype(bool)
    if kind == "lower20":
        raw = lower20
    elif kind == "strong_close":
        raw = (base & (frame["close_location"] >= threshold)).fillna(False).astype(bool)
    elif kind == "lower20_strong":
        raw = (lower20 & (frame["close_location"] >= threshold)).fillna(False).astype(bool)
    else:
        raise ValueError(kind)
    return (raw.shift(delay).fillna(False).astype(bool) & mask).astype(bool)


def _random_p90(frame: pd.DataFrame, pnl: pd.Series, events: pd.Index, horizon: int, seed: int) -> float | None:
    start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
    recent_events = events[events >= start]
    if not len(recent_events):
        return None
    cfg = EventStudyConfig(horizon=horizon, side="LONG", cost_model="dynamic", random_runs=250, random_seed=seed)
    eligible = frame.index[eligible_mask(frame, horizon) & (frame.index >= start)]
    if len(eligible) <= len(recent_events):
        return None
    values = np.asarray(pnl_for_events(frame, eligible, cfg), dtype=float)
    rng = np.random.default_rng(seed)
    totals = []
    for _ in range(250):
        positions = rng.choice(len(values), size=len(recent_events), replace=False)
        totals.append(float(values[positions].sum()))
    return float(np.quantile(totals, 0.90))


def _controls(frames: dict[str, pd.DataFrame], signals: dict[str, pd.Series], horizon: int) -> dict[str, Any]:
    recent_start = max(frame.index.max() for frame in frames.values()) - pd.Timedelta(days=RECENT_DAYS)
    real_parts: list[pd.Series] = []
    shifted_parts: dict[str, list[pd.Series]] = {str(s): [] for s in SHIFTS}
    random_p90 = []
    for i, symbol in enumerate(SYMBOLS):
        frame = frames[symbol]
        signal = signals[symbol]
        events, pnl = _pnl(frame, signal, horizon)
        recent = pnl[pnl.index >= recent_start]
        real_parts.append(recent)
        random_p90.append(_random_p90(frame, pnl, events, horizon, 20260811 + i))
        for shift in SHIFTS:
            _, shifted = _pnl(frame, signal.shift(shift).fillna(False), horizon)
            shifted_parts[str(shift)].append(shifted[shifted.index >= recent_start])
    real = pd.concat(real_parts).sort_index() if real_parts else pd.Series(dtype=float)
    shifted = {
        key: summarize_pnl(pd.concat(parts).sort_index().to_numpy(dtype=float))
        for key, parts in shifted_parts.items()
    }
    real_summary = summarize_pnl(real.to_numpy(dtype=float))
    better = [key for key, value in shifted.items() if (value.get("total_pnl_bps") or -1e18) >= (real_summary.get("total_pnl_bps") or -1e18)]
    return {
        "real": real_summary,
        "shifted": shifted,
        "better_shifted": better,
        "random_p90_sum": sum(value or 0.0 for value in random_p90),
        "random_p90_beaten": (real_summary.get("total_pnl_bps") or -1e18) > sum(value or 0.0 for value in random_p90),
        "walk_forward": _walk_forward(real, windows=6),
        "monte_carlo": _monte_carlo(real, runs=500, seed=20260811),
        "scenario_stress": _scenario_stress(real),
    }


def _monthly(pnl: pd.Series) -> list[dict[str, Any]]:
    if pnl.empty:
        return []
    return [{"period": str(period), **summarize_pnl(group.to_numpy(dtype=float))} for period, group in pnl.sort_index().groupby(pnl.index.to_period("M"))]


def main() -> None:
    frames = {symbol: _regime_features(build_asset_frame(symbol)) for symbol in SYMBOLS}
    specs = []
    for regime in ("sideways_loose", "sideways_strict"):
        for horizon in HORIZONS:
            specs.append({"kind": "lower20", "threshold": 0.55, "delay": 0, "regime": regime, "horizon": horizon, "label": "lower20_D0"})
            for delay in (0, 1, 2):
                for threshold in (0.60, 0.65, 0.70):
                    specs.append({"kind": "strong_close", "threshold": threshold, "delay": delay, "regime": regime, "horizon": horizon, "label": f"strong_close_{threshold:.2f}_D{delay}"})
                    specs.append({"kind": "lower20_strong", "threshold": threshold, "delay": delay, "regime": regime, "horizon": horizon, "label": f"lower20_strong_{threshold:.2f}_D{delay}"})
    rows = []
    for spec in specs:
        signals = {symbol: _signal(frame, spec["kind"], spec["threshold"], spec["delay"], spec["regime"]) for symbol, frame in frames.items()}
        pooled_parts = []
        per_coin = {}
        for symbol, frame in frames.items():
            events, pnl = _pnl(frame, signals[symbol], spec["horizon"])
            pooled_parts.append(pnl)
            per_coin[symbol] = {"events": int(len(events)), **_stats(pnl, frame.index.max())}
        pooled = pd.concat(pooled_parts).sort_index() if pooled_parts else pd.Series(dtype=float)
        stats = _stats(pooled, max(frame.index.max() for frame in frames.values()))
        rows.append({**spec, **stats, "per_coin": per_coin, "monthly": _monthly(pooled), "controls": None, "signals": signals})
    rows.sort(key=lambda row: (row["may_to_aug11"]["total_pnl_bps"] or -1e18, row["last120"]["total_pnl_bps"] or -1e18), reverse=True)
    controlled = []
    for row in rows:
        # Controls are reserved for candidates with a positive current window
        # and a non-trivial recent270 trace.
        if len(controlled) >= 18:
            break
        if (row["may_to_aug11"]["total_pnl_bps"] or -1e18) <= 0 or (row["last270"]["total_pnl_bps"] or -1e18) <= 0:
            continue
        signals = {symbol: _signal(frames[symbol], row["kind"], row["threshold"], row["delay"], row["regime"]) for symbol in SYMBOLS}
        enriched = dict(row)
        enriched["controls"] = _controls(frames, signals, row["horizon"])
        enriched.pop("signals", None)
        controlled.append(enriched)
    for row in rows:
        row.pop("signals", None)
    report = {
        "schema_version": "sideways_lower_band_recent_repair_v1",
        "research_only": True,
        "live_promotion": False,
        "window": {"recent_four_month_start": str(RECENT_FOUR_MONTHS), "data_end": str(max(frame.index.max() for frame in frames.values()))},
        "raw_candidates": rows,
        "controlled": controlled,
        "decision": "RESEARCH_MORE_NO_LIVE_CANDIDATE",
        "notes": [
            "May-August is treated as a current-regime diagnostic, not an optimization target.",
            "A positive recent trace is insufficient when shifted controls or MC fail.",
            "No live config or approved strategy is written.",
        ],
    }
    OUT_JSON.write_text(json.dumps(_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Yatay Alt-Band LONG — Recent Decay Repair Lab",
        "",
        "Bu dar tarama lower20 ve strong-close izlerinin güncel dört ay komşuluklarını karşılaştırır. İşlem sayısı otomatik ret değildir; shifted, WF, MC ve maliyet kapıları korunur.",
        "",
        "## Güncel pencereye göre en iyi izler",
        "",
        "| Varyant | Rejim | Delay | H | May-Aug | Son120 | Son270 | Shift | WF | MC |",
        "|---|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for row in controlled[:18]:
        c = row["controls"]
        lines.append(f"| `{row['label']}` | {row['regime']} | {row['delay']} | {row['horizon']} | {row['may_to_aug11']['total_pnl_bps']:.0f} | {row['last120']['total_pnl_bps']:.0f} | {row['last270']['total_pnl_bps']:.0f} | {','.join(c['better_shifted']) or 'clean'} | {c['walk_forward']['status']} | {c['monte_carlo']['status']} |")
    lines += ["", "## Karar", "", "Bu rapor net bir canlı aday üretmez. Recent-positive varyantlar yalnızca shifted ve Monte Carlo birlikte geçtiğinde sonraki execution/risk testine taşınır.", ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved {OUT_JSON}")
    print(f"saved {OUT_MD}")
    for row in controlled[:18]:
        c = row["controls"]
        print(row["label"], row["regime"], "D" + str(row["delay"]), "H" + str(row["horizon"]), round(row["may_to_aug11"]["total_pnl_bps"] or 0.0, 1), c["better_shifted"], c["walk_forward"]["status"], c["monte_carlo"]["status"])


if __name__ == "__main__":
    main()
