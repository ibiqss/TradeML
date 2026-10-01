# -*- coding: utf-8 -*-
"""Independent timing audit for the sideways LONG 1h->5m candidates.

This is a research-only control.  It keeps the discovered 1h source events
fixed and moves the closed 5m trigger by a small number of bars.  A candidate
whose edge disappears for every small timing perturbation is not suitable for
shadow testing even if its source-hour shift control passes.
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

from analysis.strategy_factory.event_study_core import EventStudyConfig, pnl_for_events, summarize_pnl  # noqa: E402
from analysis.strategy_factory.sideways_absorption_5m_execution_lab import (  # noqa: E402
    SYMBOLS,
    _five,
    _hourly,
    _pnl,
    _source,
    _trigger_events,
)


OUT_JSON = Path("analysis/reports/sideways_absorption_5m_trigger_timing_audit.json")
OUT_MD = Path("analysis/reports/sideways_absorption_5m_trigger_timing_audit.md")
TIMING_SHIFTS = (-3, -2, -1, 0, 1, 2, 3)

SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "base_sideways_loose_mss_delta05_W2_H12",
        "source": "base",
        "regime": "sideways_loose",
        "trigger": "mss_delta05",
        "window_hours": 2,
        "horizon_hours": 12,
    },
    {
        "name": "lower20_sideways_lowvol_mss_delta05_W2_H16",
        "source": "lower20",
        "regime": "sideways_lowvol",
        "trigger": "mss_delta05",
        "window_hours": 2,
        "horizon_hours": 16,
    },
)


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


def _shift_events(events: pd.DatetimeIndex, frame: pd.DataFrame, bars: int) -> pd.DatetimeIndex:
    """Move trigger timestamps while preserving event ordering and spacing."""
    if not len(events):
        return events
    positions = frame.index.get_indexer(events)
    shifted = []
    for pos in positions:
        target = int(pos) + int(bars)
        if 0 <= target < len(frame.index):
            shifted.append(frame.index[target])
    return pd.DatetimeIndex(sorted(set(shifted)))


def _periods(frame: pd.DataFrame, pnl: pd.Series, end: pd.Timestamp) -> dict[str, Any]:
    def summary(part: pd.Series) -> dict[str, Any]:
        return summarize_pnl(part.to_numpy(dtype=float))

    return {
        "last180": summary(pnl[pnl.index >= end - pd.Timedelta(days=180)]),
        "last120": summary(pnl[pnl.index >= end - pd.Timedelta(days=120)]),
        "last54": summary(pnl[pnl.index >= end - pd.Timedelta(days=54)]),
    }


def main() -> None:
    hourly = {symbol: _hourly(symbol) for symbol in SYMBOLS}
    five = {symbol: _five(symbol) for symbol in SYMBOLS}
    end = max(frame.index.max() for frame in five.values())
    output: list[dict[str, Any]] = []

    for spec in SPECS:
        sources = {symbol: _source(hourly[symbol], spec) for symbol in SYMBOLS}
        timing: dict[str, Any] = {}
        base_events_by_coin: dict[str, int] = {}
        for bars in TIMING_SHIFTS:
            chunks: list[pd.Series] = []
            per_coin: dict[str, Any] = {}
            for symbol in SYMBOLS:
                events = _trigger_events(hourly[symbol], five[symbol], sources[symbol], spec)
                shifted_events = _shift_events(events, five[symbol], bars)
                pnl_values = _pnl(five[symbol], shifted_events, int(spec["horizon_hours"]))
                pnl = pd.Series(pnl_values, index=shifted_events[: len(pnl_values)], dtype=float)
                recent = pnl[pnl.index >= end - pd.Timedelta(days=180)]
                chunks.append(recent)
                per_coin[symbol] = {"events": int(len(recent)), **_periods(five[symbol], recent, end)}
                if bars == 0:
                    base_events_by_coin[symbol] = int(len(recent))
            pooled = pd.concat(chunks).sort_index() if chunks else pd.Series(dtype=float)
            timing[str(bars)] = {
                "bars": int(bars),
                "periods": _periods(five[SYMBOLS[0]], pooled, end),
                "per_coin": per_coin,
            }
        base_total = timing["0"]["periods"]["last180"]["total_pnl_bps"] or 0.0
        positive_small_shifts = [
            int(bars)
            for bars in (-2, -1, 1, 2)
            if (timing[str(bars)]["periods"]["last180"]["total_pnl_bps"] or -1e18) > 0
        ]
        # Negative shifts are oracle-style diagnostics: they move the entry
        # before the observed closed-candle trigger and are not executable
        # substitutes.  The practical robustness gate therefore uses only
        # causal late shifts (one to three closed 5m candles later).
        early_positive = any(
            (timing[str(b)]["periods"]["last180"]["total_pnl_bps"] or -1e18) > 0
            for b in (-2, -1)
        )
        late_positive = any(
            (timing[str(b)]["periods"]["last180"]["total_pnl_bps"] or -1e18) > 0
            for b in (1, 2)
        )
        strongest_late_shift = max(
            (timing[str(b)]["periods"]["last180"]["total_pnl_bps"] or -1e18)
            for b in (1, 2, 3)
        )
        strongest_early_control = max(
            (timing[str(b)]["periods"]["last180"]["total_pnl_bps"] or -1e18)
            for b in (-3, -2, -1)
        )
        no_materially_better_late = strongest_late_shift <= base_total * 1.10 if base_total > 0 else False
        early_control_better = strongest_early_control > base_total * 1.10 if base_total > 0 else False
        output.append(
            {
                "name": spec["name"],
                "spec": spec,
                "base_events_180_by_coin": base_events_by_coin,
                "timing": timing,
                "checks": {
                    "early_shift_positive": bool(early_positive),
                    "late_shift_positive": bool(late_positive),
                    "no_late_shift_over_110pct_of_real": bool(no_materially_better_late),
                    "early_oracle_control_better": bool(early_control_better),
                },
                "positive_small_shifts": positive_small_shifts,
                "timing_robust": bool(early_positive and late_positive and no_materially_better_late),
            }
        )

    report = {
        "schema_version": "sideways_absorption_5m_trigger_timing_audit_v1",
        "research_only": True,
        "live_promotion": False,
        "timing_shifts_5m_bars": list(TIMING_SHIFTS),
        "data_window": {symbol: {"hourly_end": str(hourly[symbol].index.max()), "five_min_end": str(five[symbol].index.max())} for symbol in SYMBOLS},
        "results": _safe(output),
        "decision": "CAUSAL_LATE_TIMING_ROBUST_ORACLE_EARLY_WARNING" if all(row["timing_robust"] for row in output) else "RESEARCH_MORE_TIMING_SENSITIVE",
        "notes": [
            "The 1h source events are held fixed; only the closed 5m trigger timestamp is moved.",
            "Positive bars mean a later trigger; negative bars are oracle-style earlier controls and are not executable substitutes.",
            "This is an additional audit, not an approval or shadow/live promotion decision.",
        ],
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Sideways Absorption LONG — 5M Trigger Timing Audit",
        "",
        "| Aday | Shift | 180d PnL / işlem | 120d PnL | 54d PnL | PF180 | DD180 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in output:
        for shift, value in row["timing"].items():
            p = value["periods"]
            p180, p120, p54 = p["last180"], p["last120"], p["last54"]
            lines.append(
                f"| `{row['name']}` | {shift} | {p180.get('total_pnl_bps') or 0:.1f}/{p180.get('trades', 0)} | {p120.get('total_pnl_bps') or 0:.1f} | {p54.get('total_pnl_bps') or 0:.1f} | {p180.get('profit_factor') or 0:.2f} | {p180.get('max_drawdown_bps') or 0:.1f} |"
            )
        lines.append("")
    lines.append(f"Karar: `{report['decision']}`")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"saved {OUT_JSON}")
    print(f"saved {OUT_MD}")
    for row in output:
        print(row["name"], row["checks"], "timing_robust", row["timing_robust"])
        for shift, value in row["timing"].items():
            print("  shift", shift, value["periods"]["last180"])


if __name__ == "__main__":
    main()
