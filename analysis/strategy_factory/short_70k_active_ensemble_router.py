# -*- coding: utf-8 -*-
"""Research-only ensemble router for the active SHORT regimes.

This is a bounded extension of the single-family router.  For each active
regime and common horizon, each symbol may contribute at most K distinct
mechanism families.  All choices are made on the first 70% of the 730-day
window; the canonical evaluator then replays the selected union unchanged.
No candidate, shadow bundle, or live configuration is written.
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

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    classify_regimes,
    evaluate_experiment,
    save_report,
)
from analysis.strategy_factory.short_70k_active_mechanism_expansion import (  # noqa: E402
    HORIZONS,
    SYMBOLS,
    _macro,
    _mechanisms,
    _prep,
)
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


REGIMES = SHORT_ACTIVE_REGIMES
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0
COST_BPS = 20.0
K_VALUES = (1, 2, 3)


def _scope(frames: dict[str, pd.DataFrame], days: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(days))
    split = start + (end - start) * 0.70
    return start, split, end


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, int(horizon)))


def _values(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int) -> list[float]:
    values: list[float] = []
    for timestamp in events:
        index = int(frame.index.get_loc(timestamp))
        if index + int(horizon) >= len(frame):
            continue
        entry = float(frame["open"].iloc[index + 1])
        exit_price = float(frame["close"].iloc[index + int(horizon)])
        if np.isfinite(entry) and entry > 0.0 and np.isfinite(exit_price):
            values.append((entry - exit_price) / entry * 10_000.0 - COST_BPS)
    return values


def _stats(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"trades": 0, "net_bps": 0.0, "pf": None, "avg_bps": None}
    positive = float(array[array > 0.0].sum())
    negative = float(-array[array < 0.0].sum())
    return {
        "trades": int(len(array)),
        "net_bps": float(array.sum()),
        "pf": float(positive / negative) if negative else None,
        "avg_bps": float(array.mean()),
    }


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_short_active_ensemble_h{int(horizon)}_v1",
        timeframe="1h",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 10, top_per_regime: int = 3) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}
    tables = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    mechanisms = _mechanisms()
    macro = _macro(frames)

    # Precompute every causal candidate once.  Selection never reads holdout
    # or full-sample values; those are retained only for the report.
    rows: list[dict[str, Any]] = []
    for regime in REGIMES:
        for symbol, frame in frames.items():
            regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
            for mechanism in mechanisms:
                base = mechanism.fn(frame).fillna(False).astype(bool) & regime_mask
                for state_name, state in macro.items():
                    signal = base & state.reindex(frame.index).fillna(False)
                    for horizon in HORIZONS:
                        events = _events(frame, signal, int(horizon), start, end)
                        train_events = [event for event in events if event < split]
                        holdout_events = [event for event in events if event >= split]
                        rows.append({
                            "regime": regime,
                            "symbol": symbol,
                            "mechanism": mechanism.name,
                            "macro_state": state_name,
                            "horizon_bars": int(horizon),
                            "train": _stats(_values(frame, train_events, int(horizon))),
                            "holdout": _stats(_values(frame, holdout_events, int(horizon))),
                            "full": _stats(_values(frame, events, int(horizon))),
                            "events": events,
                        })

    choices: dict[str, list[dict[str, Any]]] = {}
    shortlist: dict[str, list[dict[str, Any]]] = {}
    for regime in REGIMES:
        ranked_regime: list[dict[str, Any]] = []
        for horizon in HORIZONS:
            selected_by_symbol: dict[str, list[dict[str, Any]]] = {}
            train_values: list[float] = []
            holdout_values: list[float] = []
            full_values: list[float] = []
            for symbol in SYMBOLS:
                candidates = [
                    row for row in rows
                    if row["regime"] == regime
                    and row["symbol"] == symbol
                    and row["horizon_bars"] == int(horizon)
                    and int(row["train"]["trades"]) >= 10
                ]
                # Do not select two macro labels for the same mechanism: the
                # ensemble dimension is mechanism diversity, not duplicate
                # aliases of one signal.
                candidates.sort(key=lambda row: float(row["train"].get("net_bps") or -1e18), reverse=True)
                picks: list[dict[str, Any]] = []
                used_mechanisms: set[str] = set()
                for candidate in candidates:
                    if candidate["mechanism"] in used_mechanisms:
                        continue
                    picks.append(candidate)
                    used_mechanisms.add(candidate["mechanism"])
                    if len(picks) >= max(K_VALUES):
                        break
                selected_by_symbol[symbol] = [
                    {key: pick[key] for key in ("mechanism", "macro_state", "train", "holdout", "full")}
                    for pick in picks
                ]
                for pick in picks:
                    train_values.extend(_values(frames[symbol], [event for event in pick["events"] if event < split], int(horizon)))
                    holdout_values.extend(_values(frames[symbol], [event for event in pick["events"] if event >= split], int(horizon)))
                    full_values.extend(_values(frames[symbol], pick["events"], int(horizon)))
            for k in K_VALUES:
                # For each K, use the first K mechanism picks per symbol.  The
                # union is scored as one position stream by the canonical
                # next-open scheduler, so overlapping signals cannot double
                # count capital.
                train_k: list[float] = []
                hold_k: list[float] = []
                full_k: list[float] = []
                for symbol in SYMBOLS:
                    picks = selected_by_symbol[symbol][:k]
                    events: list[pd.Timestamp] = []
                    for pick in picks:
                        match = next(
                            row for row in rows
                            if row["regime"] == regime
                            and row["symbol"] == symbol
                            and row["mechanism"] == pick["mechanism"]
                            and row["macro_state"] == pick["macro_state"]
                            and row["horizon_bars"] == int(horizon)
                        )
                        events.extend(match["events"])
                    events = sorted(set(events))
                    events = list(non_overlapping_event_index(frames[symbol], pd.Series(True, index=events), int(horizon))) if events else []
                    train_k.extend(_values(frames[symbol], [event for event in events if event < split], int(horizon)))
                    hold_k.extend(_values(frames[symbol], [event for event in events if event >= split], int(horizon)))
                    full_k.extend(_values(frames[symbol], events, int(horizon)))
                train = _stats(train_k); holdout = _stats(hold_k); full = _stats(full_k)
                ranked_regime.append({
                    "regime": regime,
                    "horizon_bars": int(horizon),
                    "k": int(k),
                    "selected_by_symbol": {symbol: selected_by_symbol[symbol][:k] for symbol in SYMBOLS},
                    "train": train,
                    "holdout": holdout,
                    "full": full,
                    "selection_score": float(train.get("net_bps") or -1e18) if int(train.get("trades") or 0) >= 20 else -1e18,
                })
        ordered = sorted(ranked_regime, key=lambda item: (-float(item["selection_score"]), int(item["k"]), int(item["horizon_bars"])))
        shortlist[regime] = ordered[:max(1, int(top_per_regime))]
        choices[regime] = ordered[0] if ordered else {}

    # Canonical validation is run only on the train-selected top rows.
    data_snapshot = canonical_hash({symbol: {"rows": len(frame), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()} for symbol, frame in frames.items()})
    context_snapshot = canonical_hash({"mechanisms": [item.name for item in mechanisms], "macro": list(macro), "oi_sources": {symbol: frames[symbol].attrs.get("oi_source") for symbol in SYMBOLS}})
    mechanism_map = {item.name: item for item in mechanisms}
    validation: list[dict[str, Any]] = []
    for regime, candidates in shortlist.items():
        for choice in candidates:
            horizon = int(choice["horizon_bars"])
            signals: dict[str, pd.Series] = {}
            for symbol, frame in frames.items():
                signal = pd.Series(False, index=frame.index)
                for pick in choice["selected_by_symbol"].get(symbol, []):
                    mechanism = mechanism_map[pick["mechanism"]]
                    state = macro[pick["macro_state"]].reindex(frame.index).fillna(False)
                    regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
                    signal |= mechanism.fn(frame).fillna(False).astype(bool) & state & regime_mask
                signals[symbol] = signal & (frame.index >= start) & (frame.index < end)
            spec = ExperimentSpec(
                experiment_id=f"short_70k_active_ensemble_{regime}_{horizon}_k{choice['k']}",
                candidate_id="SHORT_70K_ACTIVE_ENSEMBLE_ROUTER",
                candidate_version="short_70k_active_ensemble_router_v1",
                sleeve="regime_short_research",
                side="SHORT",
                timeframe="1h",
                regime_id=regime,
                symbols=SYMBOLS,
                execution_profile=_profile(horizon),
                exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                data_snapshot_id=data_snapshot,
                context_snapshot_id=context_snapshot,
                recent_days=120,
                holdout_days=max(1, int(round(scope_days * 0.30))),
                random_runs=max(10, int(random_runs)),
                random_seed=20260901,
                base_latency_bars=0,
                latency_grid=(0, 1, 2, 4),
            )
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {
                "family": "per_symbol_mechanism_ensemble_macro_router",
                "regime": regime,
                "horizon_bars": horizon,
                "k": int(choice["k"]),
                "selected_by_symbol": {
                    symbol: [{"mechanism": item["mechanism"], "macro_state": item["macro_state"]} for item in choice["selected_by_symbol"].get(symbol, [])]
                    for symbol in SYMBOLS
                },
                "selection": "train_only_per_symbol_distinct_mechanism_union",
                "target_net_return_bps": TARGET_BPS,
                "target_is_not_acceptance_gate": True,
            }
            validation.append(result)

    return {
        "schema_version": "short_70k_active_ensemble_router_v1",
        "report": "SHORT_70K_ACTIVE_ENSEMBLE_ROUTER",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)},
        "search_policy": {"mechanisms": [item.name for item in mechanisms], "macro_states": list(macro), "horizons": list(HORIZONS), "k_grid": list(K_VALUES), "selection": "train_only_per_symbol_distinct_mechanism_union", "target_bps_per_regime": TARGET_BPS, "no_promotion": True},
        "selected_by_regime": choices,
        "shortlist_by_regime": shortlist,
        "canonical_validation": validation,
        "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "separate research target, not an acceptance gate"},
        "report_hash": canonical_hash({"selected": choices, "validation": [(item.get("status"), item.get("mechanism_research", {}).get("regime"), item.get("mechanism_research", {}).get("k")) for item in validation], "data_snapshot": data_snapshot}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=10)
    parser.add_argument("--top-per-regime", type=int, default=3)
    parser.add_argument("--save", default="analysis/reports/short_70k_active_ensemble_router_1h_730d_20260901.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), top_per_regime=max(1, int(args.top_per_regime)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for regime, choice in report["selected_by_regime"].items():
        print(regime, "h", choice.get("horizon_bars"), "k", choice.get("k"), "full", choice.get("full", {}).get("trades"), round(float(choice.get("full", {}).get("net_bps") or 0.0), 1), "hold", round(float(choice.get("holdout", {}).get("net_bps") or 0.0), 1))
    for result in report["canonical_validation"]:
        full = result.get("pooled", {}).get("full", {})
        meta = result.get("mechanism_research", {})
        print("canonical", meta.get("regime"), meta.get("horizon_bars"), "k", meta.get("k"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
