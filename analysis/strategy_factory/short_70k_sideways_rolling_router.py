# -*- coding: utf-8 -*-
"""Causal rolling router for the SIDEWAYS_LOWVOL SHORT research target.

Each symbol is re-ranked only from a trailing training window.  The selected
family/horizon is then frozen for the next test segment.  This is deliberately
an exploratory research artifact: it does not create a candidate or a bundle.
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

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.research_experiment import classify_regimes  # noqa: E402
from analysis.strategy_factory.short_70k_regime_mechanism_router import (  # noqa: E402
    Candidate,
    HORIZONS,
    SYMBOLS,
    _events_with_specs,
    _merge_frames,
)
from analysis.strategy_factory.short_70k_sideways_context_router import (  # noqa: E402
    GATES,
    _gate_mask,
    _pool,
)


SCOPE_DAYS = 730
REGIME = "SIDEWAYS_LOWVOL"
TRAIN_WINDOWS = (120, 180, 270)
TEST_STEPS = (30, 60)


def _stats(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    if not len(arr):
        return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None, "win_rate": None}
    wins = float(arr[arr > 0].sum())
    losses = float(-arr[arr < 0].sum())
    return {
        "trades": int(len(arr)),
        "net_bps": float(arr.sum()),
        "avg_bps": float(arr.mean()),
        "pf": float(wins / losses) if losses else None,
        "win_rate": float((arr > 0).mean()),
    }


def _event_values(frame: pd.DataFrame, scheduled: list[tuple[int, Candidate]]) -> list[tuple[pd.Timestamp, float]]:
    opens = frame["open"].to_numpy(dtype=float)
    closes = frame["close"].to_numpy(dtype=float)
    out: list[tuple[pd.Timestamp, float]] = []
    for index, spec in scheduled:
        exit_index = int(index) + int(spec.horizon)
        entry_index = int(index) + 1
        if entry_index >= len(frame) or exit_index >= len(frame):
            continue
        entry = float(opens[entry_index])
        exit_price = float(closes[exit_index])
        if np.isfinite(entry) and entry > 0 and np.isfinite(exit_price):
            # Same canonical 20 bps round-trip cost used by the source routers.
            out.append((frame.index[int(index)], (entry - exit_price) / entry * 10000.0 - 20.0))
    return out


def _schedule_global(occurrences: list[tuple[int, Candidate]]) -> list[tuple[int, Candidate]]:
    """Schedule one position per symbol across all rolling segments."""
    accepted: list[tuple[int, Candidate]] = []
    blocked_until = -1
    for index, spec in sorted(occurrences, key=lambda item: (int(item[0]), -float(item[1].train_score), item[1].name, item[1].horizon)):
        if int(index) < blocked_until:
            continue
        accepted.append((int(index), spec))
        blocked_until = int(index) + int(spec.horizon)
    return accepted


def _choose(pool: list[Candidate], mode: str) -> Candidate:
    if mode == "avg_bps":
        return sorted(pool, key=lambda item: (-(item.train_score / max(1, item.train_trades)), -item.train_score, item.name, item.horizon))[0]
    return sorted(pool, key=lambda item: (-item.train_score, item.name, item.horizon))[0]


def _run_symbol(
    symbol: str,
    frame: pd.DataFrame,
    breadth: pd.DataFrame,
    scope_start: pd.Timestamp,
    scope_end: pd.Timestamp,
    gate: str,
    train_window_days: int,
    test_step_days: int,
    min_train_trades: int,
    selection_mode: str,
) -> tuple[list[tuple[pd.Timestamp, float]], list[dict[str, Any]]]:
    regime_table = classify_regimes(frame, timeframe="1h")
    regime_mask = regime_table["regime_id"].eq(REGIME).fillna(False)
    btc_return24 = frame["close"].pct_change(24)
    context_mask = _gate_mask(gate, frame, breadth, btc_return24).fillna(False)
    signal_mask = regime_mask & context_mask
    occurrences: list[tuple[int, Candidate]] = []
    choices: list[dict[str, Any]] = []
    first_test = scope_start + pd.Timedelta(days=int(train_window_days))
    cursor = first_test
    while cursor < scope_end:
        test_end = min(cursor + pd.Timedelta(days=int(test_step_days)), scope_end)
        train_start = max(scope_start, cursor - pd.Timedelta(days=int(train_window_days)))
        pool = _pool(frame, breadth, signal_mask, train_start, cursor, min_train_trades)
        if pool:
            chosen = _choose(pool, selection_mode)
            test_occurrences = _events_with_specs(frame, [chosen], cursor, test_end)
            occurrences.extend(test_occurrences)
            choices.append({
                "test_start": cursor.isoformat(),
                "test_end": test_end.isoformat(),
                "train_start": train_start.isoformat(),
                "train_end": cursor.isoformat(),
                "family": chosen.name,
                "source": chosen.source,
                "horizon_1h": chosen.horizon,
                "train_score": chosen.train_score,
                "train_trades": chosen.train_trades,
            })
        else:
            choices.append({"test_start": cursor.isoformat(), "test_end": test_end.isoformat(), "status": "INSUFFICIENT_TRAIN"})
        cursor = test_end
    scheduled = _schedule_global(occurrences)
    return _event_values(frame, scheduled), choices


def run(*, scope_days: int = SCOPE_DAYS, gate: str = "all", train_window_days: int = 180, test_step_days: int = 30, min_train_trades: int = 20, selection_mode: str = "net_bps") -> dict[str, Any]:
    if gate not in GATES:
        raise ValueError(f"unsupported gate: {gate}")
    if int(train_window_days) <= 0 or int(test_step_days) <= 0:
        raise ValueError("window and test step must be positive")
    wide, breadth = _merge_frames()
    scope_end = min(frame.index.max() for frame in wide.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    recent_start = scope_end - pd.Timedelta(days=120)
    pooled: list[tuple[pd.Timestamp, float]] = []
    by_symbol: dict[str, Any] = {}
    for symbol, frame in wide.items():
        events, choices = _run_symbol(symbol, frame, breadth[symbol], scope_start, scope_end, gate, train_window_days, test_step_days, min_train_trades, selection_mode)
        pooled.extend(events)
        by_symbol[symbol] = {"events": len(events), "choices": choices, "full": _stats([value for _, value in events])}
    pooled.sort(key=lambda item: item[0])
    return {
        "schema_version": "short_70k_sideways_rolling_router_v1",
        "report": "SHORT_70K_SIDEWAYS_ROLLING_ROUTER",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "regime": REGIME,
        "gate": gate,
        "selection": {"mode": selection_mode, "train_window_days": int(train_window_days), "test_step_days": int(test_step_days), "min_train_trades": int(min_train_trades), "cost_bps": 20.0, "one_position_per_symbol": True},
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "first_test": (scope_start + pd.Timedelta(days=int(train_window_days))).isoformat(), "recent_days": 120},
        "pooled": {
            "full": _stats([value for _, value in pooled]),
            "recent_120d": _stats([value for timestamp, value in pooled if timestamp >= recent_start]),
            "pre_recent": _stats([value for timestamp, value in pooled if timestamp < recent_start]),
        },
        "by_symbol": by_symbol,
        "target_net_bps": 70000.0,
        "report_hash": canonical_hash({"regime": REGIME, "gate": gate, "selection": {"mode": selection_mode, "train_window_days": int(train_window_days), "test_step_days": int(test_step_days)}, "pooled": [(timestamp.isoformat(), value) for timestamp, value in pooled]}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--gate", default="all", choices=list(GATES))
    parser.add_argument("--train-window-days", type=int, default=180)
    parser.add_argument("--test-step-days", type=int, default=30)
    parser.add_argument("--min-train-trades", type=int, default=20)
    parser.add_argument("--selection-mode", choices=["net_bps", "avg_bps"], default="net_bps")
    parser.add_argument("--save", default="analysis/reports/short_70k_sideways_rolling_router_1h_730d_20260901.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), gate=str(args.gate), train_window_days=max(30, int(args.train_window_days)), test_step_days=max(1, int(args.test_step_days)), min_train_trades=max(1, int(args.min_train_trades)), selection_mode=str(args.selection_mode))
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {path}")
    print("pooled", report["pooled"])


if __name__ == "__main__":
    main()
