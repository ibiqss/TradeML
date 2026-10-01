# -*- coding: utf-8 -*-
"""Audit the three-regime SHORT program before mechanism search.

This is an evidence/read-only report.  It measures canonical bar occupancy
and train-eligible BTC/ETH/SOL event capacity for the declared three-regime
scope.  It does not create a candidate, shadow bundle, live configuration or
order.  An empty slot is reported as ``EMPTY_TRAIN_CAPACITY`` rather than
being assigned an artificial 70k result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.research_experiment import classify_regimes
from analysis.strategy_factory.short_70k_wide_breadth_screen import (
    HORIZONS,
    _events,
    _families,
    _load,
    _values,
)
from analysis.strategy_factory.short_regime_scope import (
    SHORT_ACTIVE_REGIMES,
    SHORT_DECLARED_REGIMES,
    SHORT_EMPTY_SLOT_REGIMES,
    SHORT_REGIME_SCOPE_VERSION,
    SHORT_SYMBOLS,
    SHORT_TARGET_BPS,
)


SCOPE_DAYS = 730
EVENT_HORIZON = 48
MIN_TRAIN_TRADES = 20


def _stats(values: list[float]) -> dict[str, Any]:
    values_array = np.asarray(values, dtype=float)
    if not len(values_array):
        return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None}
    wins = float(values_array[values_array > 0.0].sum())
    losses = float(-values_array[values_array < 0.0].sum())
    return {
        "trades": int(len(values_array)),
        "net_bps": float(values_array.sum()),
        "avg_bps": float(values_array.mean()),
        "pf": float(wins / losses) if losses else None,
    }


def _values(frame: pd.DataFrame, indices: list[int], horizon: int) -> list[float]:
    opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
    closes = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    values: list[float] = []
    for index in indices:
        index = int(index)
        if index + 1 >= len(frame) or index + int(horizon) >= len(frame):
            continue
        if not np.isfinite(opens[index + 1]) or opens[index + 1] <= 0.0:
            continue
        if not np.isfinite(closes[index + int(horizon)]):
            continue
        values.append((opens[index + 1] - closes[index + int(horizon)]) / opens[index + 1] * 10000.0 - 20.0)
    return values


def build_report(*, scope_days: int = SCOPE_DAYS) -> dict[str, Any]:
    frames = _load()
    frames = {symbol: frames[symbol] for symbol in SHORT_SYMBOLS}
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = start + (end - start) * 0.70
    families = _families
    per_symbol: dict[str, Any] = {}
    pooled_event_counts = {regime: 0 for regime in SHORT_DECLARED_REGIMES}
    pooled_train_counts = {regime: 0 for regime in SHORT_DECLARED_REGIMES}
    pooled_selected_counts = {regime: 0 for regime in SHORT_DECLARED_REGIMES}
    pooled_selected_train_counts = {regime: 0 for regime in SHORT_DECLARED_REGIMES}

    for symbol, frame in frames.items():
        table = classify_regimes(frame, timeframe="1h")
        scoped = table.loc[(table.index >= start) & (table.index < end)]
        counts = {regime: int(scoped["regime_id"].eq(regime).sum()) for regime in SHORT_DECLARED_REGIMES}
        total = int(len(scoped))
        bar_percentages = {regime: (counts[regime] / total * 100.0 if total else 0.0) for regime in SHORT_DECLARED_REGIMES}
        family_rows: dict[str, Any] = {}
        selected_router: dict[str, Any] = {}
        for regime in SHORT_DECLARED_REGIMES:
            regime_mask = table["regime_id"].eq(regime)
            family_rows[regime] = {}
            for family_name, signal in families(frame).items():
                events = _events(signal.fillna(False).astype(bool) & regime_mask.fillna(False), frame.index, start, end, EVENT_HORIZON)
                train_events = [int(item) for item in events if frame.index[int(item)] < split]
                family_rows[regime][family_name] = {
                    "events_h48": int(len(events)),
                    "train_events_h48": int(len(train_events)),
                    "train_net_bps_h48": float(sum(_values(frame, train_events, EVENT_HORIZON))),
                }
                pooled_event_counts[regime] += int(len(events))
                pooled_train_counts[regime] += int(len(train_events))

            # The actual 70/30 program split is based on the selected breadth
            # router's train-only family/horizon per symbol, not a union of
            # overlapping probes.  This is the same accounting used by the
            # three-regime breadth router report.
            best: tuple[float, str, int, list[int], list[int]] | None = None
            for family_name, signal in families(frame).items():
                masked = signal.fillna(False).astype(bool) & regime_mask.fillna(False)
                for horizon in HORIZONS:
                    events = _events(masked, frame.index, start, end, int(horizon))
                    train_events = [int(item) for item in events if frame.index[int(item)] < split]
                    train_values = _values(frame, train_events, int(horizon))
                    if len(train_values) < MIN_TRAIN_TRADES:
                        continue
                    score = float(sum(train_values))
                    if best is None or score > best[0]:
                        best = (score, str(family_name), int(horizon), [int(item) for item in events], train_events)
            if best is not None:
                _, family_name, horizon, selected_events, selected_train_events = best
                pooled_selected_counts[regime] += len(selected_events)
                pooled_selected_train_counts[regime] += len(selected_train_events)
                selected_router[regime] = {
                    "family": family_name,
                    "horizon_bars": horizon,
                    "events_h48_equivalent": len(selected_events) if horizon == EVENT_HORIZON else None,
                    "events": len(selected_events),
                    "train_events": len(selected_train_events),
                    "train_net_bps": float(sum(_values(frame, selected_train_events, horizon))),
                }
            else:
                selected_router[regime] = {
                    "status": "INSUFFICIENT_TRAIN_CAPACITY"
                }
        per_symbol[symbol] = {
            "bars": total,
            "bar_counts": counts,
            "bar_percentages": bar_percentages,
            "families_h48": family_rows,
            "selected_router": selected_router,
        }

    total_selected = sum(pooled_selected_counts.values())
    pooled_bar_counts = {regime: int(sum(item["bar_counts"][regime] for item in per_symbol.values())) for regime in SHORT_DECLARED_REGIMES}
    total_bars = sum(pooled_bar_counts.values())
    bar_percentages = {
        regime: (pooled_bar_counts[regime] / total_bars * 100.0 if total_bars else 0.0)
        for regime in SHORT_DECLARED_REGIMES
    }
    event_percentages = {
        regime: (pooled_selected_counts[regime] / total_selected * 100.0 if total_selected else 0.0)
        for regime in SHORT_DECLARED_REGIMES
    }
    statuses = {}
    for regime in SHORT_DECLARED_REGIMES:
        if regime in SHORT_EMPTY_SLOT_REGIMES and pooled_selected_train_counts[regime] < MIN_TRAIN_TRADES:
            statuses[regime] = "EMPTY_TRAIN_CAPACITY"
        elif regime in SHORT_ACTIVE_REGIMES:
            statuses[regime] = "ACTIVE_RESEARCH_SCOPE"
        else:
            statuses[regime] = "DECLARED_DIAGNOSTIC_SLOT"
    return {
        "schema_version": "short_three_regime_scope_audit_v1",
        "report": "SHORT_THREE_REGIME_SCOPE_AUDIT",
        "generated_at": pd.Timestamp.now(tz="UTC"),
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope_contract": {
            "version": SHORT_REGIME_SCOPE_VERSION,
            "declared_regimes": list(SHORT_DECLARED_REGIMES),
            "active_regimes": list(SHORT_ACTIVE_REGIMES),
            "empty_slot_regimes": list(SHORT_EMPTY_SLOT_REGIMES),
            "excluded_classifier_labels": ["SIDEWAYS_SHOCK"],
            "symbols": list(SHORT_SYMBOLS),
            "target_net_bps_per_active_regime": SHORT_TARGET_BPS,
        },
        "scope": {
            "timeframe": "1h",
            "scope_days": int(scope_days),
            "scope_start": start,
            "train_end": split,
            "scope_end": end,
            "event_horizon_bars": EVENT_HORIZON,
            "min_train_trades": MIN_TRAIN_TRADES,
        },
        "pooled": {
            "bar_counts": pooled_bar_counts,
            "bar_percentages": bar_percentages,
            "train_event_counts_h48": pooled_train_counts,
            "selected_train_event_counts": pooled_selected_train_counts,
            "all_event_counts_h48": pooled_event_counts,
            "selected_event_counts_h48": pooled_selected_counts,
            "selected_event_percentages": event_percentages,
        },
        "status_by_regime": statuses,
        "per_symbol": per_symbol,
        "interpretation": [
            "The 70/30 split is the selected train-event capacity of SIDEWAYS_LOWVOL and TRANSITION, not a claim that raw bars are exactly 70/30.",
            "HIGH_VOL_TREND remains a declared slot but is not assigned a target when train capacity is empty.",
            "SIDEWAYS_SHOCK is outside this three-regime SHORT program and is not searched or pooled into the target.",
        ],
        "report_hash": canonical_hash({"scope_contract": SHORT_REGIME_SCOPE_VERSION, "pooled": {"train": pooled_train_counts, "selected": pooled_selected_counts, "selected_train": pooled_selected_train_counts}, "per_symbol": per_symbol}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--save", default="analysis/reports/short_70k_three_regime_scope_audit_1h_730d_20260901.json")
    args = parser.parse_args()
    report = build_report(scope_days=max(60, int(args.scope_days)))
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Saved: {path}")
    print("selected_event_percentages", report["pooled"]["selected_event_percentages"])
    for regime, status in report["status_by_regime"].items():
        print(regime, status, "train_events", report["pooled"]["train_event_counts_h48"][regime])


if __name__ == "__main__":
    main()
