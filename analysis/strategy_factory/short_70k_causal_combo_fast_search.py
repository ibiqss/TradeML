# -*- coding: utf-8 -*-
"""Fast, pre-registered SHORT mechanism screen.

This is a research-only companion to ``short_70k_feature_interaction_search``.
It asks the same causal question (price structure + pressure + confirmation)
but computes the coarse train ranking with NumPy masks before sending only a
small, untouched set to the canonical contract evaluator.  No candidate,
bundle, live config or runtime state is written.
"""

from __future__ import annotations

import argparse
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
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_feature_interaction_search import _atoms, _prep, _scope  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
HORIZONS = (24, 48, 72, 96)
TARGET_BPS = 70_000.0
COST_BPS = 20.0


def _fast_events(mask: np.ndarray, horizon: int, first: int, last: int) -> np.ndarray:
    """First-signal-wins event positions, using the same horizon contract."""

    positions = np.flatnonzero(mask)
    positions = positions[(positions >= int(first)) & (positions <= int(last) - int(horizon) - 1)]
    if not len(positions):
        return positions.astype(int)
    kept: list[int] = []
    last_exit = -1
    for position in positions.tolist():
        if int(position) <= last_exit:
            continue
        kept.append(int(position))
        last_exit = int(position) + int(horizon)
    return np.asarray(kept, dtype=int)


def _returns(frame: pd.DataFrame, events: np.ndarray, horizon: int) -> np.ndarray:
    if not len(events):
        return np.asarray([], dtype=float)
    entry = frame["open"].to_numpy(dtype=float)[events + 1]
    close = frame["close"].to_numpy(dtype=float)[events + int(horizon)]
    valid = np.isfinite(entry) & (entry > 0) & np.isfinite(close)
    return ((entry[valid] - close[valid]) / entry[valid] * 10000.0) - COST_BPS


def _stats(values: np.ndarray) -> dict[str, Any]:
    if not len(values):
        return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None}
    wins = float(values[values > 0].sum())
    losses = float(-values[values < 0].sum())
    return {
        "trades": int(len(values)),
        "net_bps": float(values.sum()),
        "pf": float(wins / losses) if losses > 0 else None,
        "win_rate": float((values > 0).mean()),
    }


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_short_causal_combo_fast_v1",
        timeframe="1h",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 30, top_n: int = 20) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = _prep(raw)
    scope_start, scope_end = _scope(frames, scope_days)
    split = scope_start + (scope_end - scope_start) * 0.70
    structures, pressures, confirmations = _atoms()

    regimes = ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK", "HIGH_VOL_TREND", "ALL_CONTEXT")
    atom_masks: dict[tuple[str, str], np.ndarray] = {}
    regime_masks: dict[tuple[str, str], np.ndarray] = {}
    for symbol, frame in frames.items():
        for atom in {item for values in structures.values() for item in values}:
            atom_masks[(symbol, atom.name)] = atom.fn(frame).fillna(False).to_numpy(dtype=bool)
        for atom in (*pressures, *confirmations):
            atom_masks[(symbol, atom.name)] = atom.fn(frame).fillna(False).to_numpy(dtype=bool)
        table = frame.attrs.get("_contract_regime_table")
        for regime in regimes:
            if regime == "ALL_CONTEXT":
                mask = np.ones(len(frame), dtype=bool)
            elif isinstance(table, pd.DataFrame):
                mask = table["regime_id"].reindex(frame.index).eq(regime).fillna(False).to_numpy(dtype=bool).copy()
            else:
                mask = np.zeros(len(frame), dtype=bool)
            # Keep the index comparison in pandas space: parquet files may
            # use microsecond-resolution UTC indexes, while ``Timestamp``
            # values expose nanoseconds internally.
            in_scope = np.asarray((frame.index >= scope_start) & (frame.index <= scope_end), dtype=bool)
            mask &= in_scope
            regime_masks[(symbol, regime)] = mask

    coarse: list[dict[str, Any]] = []
    for regime in regimes:
        for structure in structures[regime]:
            for pressure in pressures:
                for confirmation in confirmations:
                    for horizon in HORIZONS:
                        train_values: list[float] = []
                        hold_values: list[float] = []
                        counts: dict[str, int] = {}
                        for symbol, frame in frames.items():
                            mask = (
                                regime_masks[(symbol, regime)]
                                & atom_masks[(symbol, structure.name)]
                                & atom_masks[(symbol, pressure.name)]
                                & atom_masks[(symbol, confirmation.name)]
                            )
                            events = _fast_events(mask, horizon, 0, len(frame))
                            counts[symbol] = int(len(events))
                            values = _returns(frame, events, horizon)
                            event_times = frame.index[events]
                            train_events = events[event_times < split]
                            hold_events = events[event_times >= split]
                            train_values.extend(_returns(frame, train_events, horizon).tolist())
                            hold_values.extend(_returns(frame, hold_events, horizon).tolist())
                        train = _stats(np.asarray(train_values, dtype=float))
                        hold = _stats(np.asarray(hold_values, dtype=float))
                        full_values = np.asarray(train_values + hold_values, dtype=float)
                        full = _stats(full_values)
                        score = float(train["net_bps"] or -1e18) if int(train["trades"] or 0) >= 20 else -1e18
                        coarse.append({
                            "regime": regime,
                            "structure": structure.name,
                            "pressure": pressure.name,
                            "confirmation": confirmation.name,
                            "description": " + ".join((structure.description, pressure.description, confirmation.description)),
                            "horizon_bars": int(horizon),
                            "counts": counts,
                            "train": train,
                            "holdout": hold,
                            "full": full,
                            "train_score": score,
                        })

    ranked = sorted(coarse, key=lambda item: float(item["train_score"]), reverse=True)
    selected = ranked[: max(1, int(top_n))]
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "screen": "causal_combo_fast_v1"} for s, f in frames.items()})
    validation: list[dict[str, Any]] = []
    for row in selected:
        regime = str(row["regime"])
        structure = next(item for item in structures[regime] if item.name == row["structure"])
        pressure = next(item for item in pressures if item.name == row["pressure"])
        confirmation = next(item for item in confirmations if item.name == row["confirmation"])
        horizon = int(row["horizon_bars"])
        signals = {
            symbol: (
                pd.Series(
                    regime_masks[(symbol, regime)]
                    & atom_masks[(symbol, structure.name)]
                    & atom_masks[(symbol, pressure.name)]
                    & atom_masks[(symbol, confirmation.name)],
                    index=frames[symbol].index,
                )
            )
            for symbol in SYMBOLS
        }
        spec = ExperimentSpec(
            experiment_id=f"short_70k_causal_combo_{regime}_{structure.name}_{pressure.name}_{confirmation.name}_h{horizon}",
            candidate_id="SHORT_70K_CAUSAL_COMBO_FAST_RESEARCH",
            candidate_version="short_70k_causal_combo_fast_v1",
            sleeve="regime_short_research",
            side="SHORT",
            timeframe="1h",
            regime_id=regime,
            symbols=SYMBOLS,
            execution_profile=_profile(horizon),
            exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
            data_snapshot_id=data_snapshot,
            context_snapshot_id=context_snapshot,
            holdout_days=max(1, int(round(scope_days * 0.30))),
            random_runs=max(10, int(random_runs)),
        )
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {
            "family": f"causal_combo_{regime.lower()}_{structure.name}_{pressure.name}_{confirmation.name}",
            "regime": regime,
            "structure": structure.name,
            "pressure": pressure.name,
            "confirmation": confirmation.name,
            "description": row["description"],
            "horizon_bars": horizon,
            "selection": "train_only_numpy_screen_minimum_20_train_events",
            "target_net_return_bps": TARGET_BPS,
            "target_is_not_acceptance_gate": True,
        }
        validation.append(result)

    return {
        "schema_version": "short_70k_causal_combo_fast_search_v1",
        "report": "SHORT_70K_CAUSAL_COMBO_FAST_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "train_end": split.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))},
        "search_policy": {"regimes": list(regimes), "horizons": list(HORIZONS), "structures": {key: [item.name for item in values] for key, values in structures.items()}, "pressures": [item.name for item in pressures], "confirmations": [item.name for item in confirmations], "selection": "train_only_net_bps_minimum_20_events", "cost_bps": COST_BPS, "no_promotion": True},
        "coarse_count": len(coarse),
        "coarse_top": selected,
        "full_validation": validation,
        "target": {"net_return_bps": TARGET_BPS, "meaning": "research target, not acceptance gate"},
        "report_hash": canonical_hash({"coarse_top": selected, "validation": validation, "data_snapshot": data_snapshot}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=30)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--save", default="analysis/reports/short_70k_causal_combo_fast_search_1h_730d_20260831.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), top_n=max(1, int(args.top_n)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | coarse={report['coarse_count']} selected={len(report['full_validation'])}")
    for result in sorted(report["full_validation"], key=lambda item: float(item.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18), reverse=True):
        full = result.get("pooled", {}).get("full", {})
        mr = result.get("mechanism_research", {})
        print(mr.get("family"), mr.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
