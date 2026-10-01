# -*- coding: utf-8 -*-
"""Research-only long-horizon extension for active SHORT regimes.

The existing active scans stop at 144 one-hour bars.  This study keeps the
same pre-registered mechanism/context families and tests only longer fixed
horizons.  Selection is train-only and validation uses the canonical evaluator;
no candidate or runtime configuration is produced.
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
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    classify_regimes,
    evaluate_experiment,
    save_report,
)
from analysis.strategy_factory.short_70k_active_mechanism_expansion import (  # noqa: E402
    SYMBOLS,
    _macro,
    _mechanisms,
    _prep,
)
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


REGIMES = SHORT_ACTIVE_REGIMES
HORIZONS = (168, 192, 240, 288, 360)
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0
COST_BPS = 20.0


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
    out: list[float] = []
    for timestamp in events:
        position = int(frame.index.get_loc(timestamp))
        if position + int(horizon) >= len(frame):
            continue
        entry = float(frame["open"].iloc[position + 1])
        exit_price = float(frame["close"].iloc[position + int(horizon)])
        if np.isfinite(entry) and entry > 0.0 and np.isfinite(exit_price):
            out.append((entry - exit_price) / entry * 10_000.0 - COST_BPS)
    return out


def _stats(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"trades": 0, "net_bps": 0.0, "pf": None, "avg_bps": None}
    positive = float(array[array > 0.0].sum())
    negative = float(-array[array < 0.0].sum())
    return {"trades": int(len(array)), "net_bps": float(array.sum()), "pf": float(positive / negative) if negative else None, "avg_bps": float(array.mean())}


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_short_active_horizon_extension_h{int(horizon)}_v1",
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

    rows: list[dict[str, Any]] = []
    for regime in REGIMES:
        for symbol, frame in frames.items():
            regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
            for mechanism in mechanisms:
                base = mechanism.fn(frame).fillna(False).astype(bool) & regime_mask
                for state_name, state in macro.items():
                    signal = base & state.reindex(frame.index).fillna(False)
                    for horizon in HORIZONS:
                        events = _events(frame, signal, horizon, start, end)
                        train = [event for event in events if event < split]
                        holdout = [event for event in events if event >= split]
                        rows.append({
                            "regime": regime,
                            "symbol": symbol,
                            "mechanism": mechanism.name,
                            "macro_state": state_name,
                            "horizon_bars": int(horizon),
                            "train": _stats(_values(frame, train, horizon)),
                            "holdout": _stats(_values(frame, holdout, horizon)),
                            "full": _stats(_values(frame, events, horizon)),
                            "events": events,
                        })

    shortlist: dict[str, list[dict[str, Any]]] = {}
    selected_by_regime: dict[str, dict[str, Any]] = {}
    for regime in REGIMES:
        ranked: list[dict[str, Any]] = []
        for horizon in HORIZONS:
            picks: dict[str, dict[str, Any]] = {}
            train_values: list[float] = []
            holdout_values: list[float] = []
            full_values: list[float] = []
            for symbol in SYMBOLS:
                candidates = [
                    row for row in rows
                    if row["regime"] == regime and row["symbol"] == symbol and row["horizon_bars"] == int(horizon) and int(row["train"]["trades"]) >= 10
                ]
                if not candidates:
                    continue
                pick = max(candidates, key=lambda row: float(row["train"].get("net_bps") or -1e18))
                picks[symbol] = {key: pick[key] for key in ("mechanism", "macro_state", "train", "holdout", "full")}
                train_values.extend(_values(frames[symbol], [event for event in pick["events"] if event < split], int(horizon)))
                holdout_values.extend(_values(frames[symbol], [event for event in pick["events"] if event >= split], int(horizon)))
                full_values.extend(_values(frames[symbol], pick["events"], int(horizon)))
            train = _stats(train_values); holdout = _stats(holdout_values); full = _stats(full_values)
            ranked.append({"regime": regime, "horizon_bars": int(horizon), "selected_by_symbol": picks, "train": train, "holdout": holdout, "full": full, "selection_score": float(train.get("net_bps") or -1e18) if int(train.get("trades") or 0) >= 20 else -1e18})
        ordered = sorted(ranked, key=lambda item: (-float(item["selection_score"]), int(item["horizon_bars"])))
        shortlist[regime] = ordered[:max(1, int(top_per_regime))]
        selected_by_regime[regime] = ordered[0] if ordered else {}

    data_snapshot = canonical_hash({symbol: {"rows": len(frame), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()} for symbol, frame in frames.items()})
    context_snapshot = canonical_hash({"mechanisms": [item.name for item in mechanisms], "macro": list(macro), "horizons": list(HORIZONS), "oi_sources": {symbol: frames[symbol].attrs.get("oi_source") for symbol in SYMBOLS}})
    mechanism_map = {item.name: item for item in mechanisms}
    validation: list[dict[str, Any]] = []
    for regime, choices in shortlist.items():
        for choice in choices:
            horizon = int(choice["horizon_bars"])
            signals: dict[str, pd.Series] = {}
            for symbol, frame in frames.items():
                pick = choice["selected_by_symbol"].get(symbol)
                signal = pd.Series(False, index=frame.index)
                if pick:
                    mechanism = mechanism_map[pick["mechanism"]]
                    state = macro[pick["macro_state"]].reindex(frame.index).fillna(False)
                    regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
                    signal = mechanism.fn(frame).fillna(False).astype(bool) & state & regime_mask
                signals[symbol] = signal & (frame.index >= start) & (frame.index < end)
            spec = ExperimentSpec(
                experiment_id=f"short_70k_active_horizon_extension_{regime}_{horizon}",
                candidate_id="SHORT_70K_ACTIVE_HORIZON_EXTENSION",
                candidate_version="short_70k_active_horizon_extension_v1",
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
            result["mechanism_research"] = {"family": "per_symbol_extended_horizon_macro_router", "regime": regime, "horizon_bars": horizon, "selected_by_symbol": {symbol: {"mechanism": item.get("mechanism"), "macro_state": item.get("macro_state")} for symbol, item in choice["selected_by_symbol"].items()}, "selection": "train_only_per_symbol_mechanism_macro_with_extended_horizons", "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}
            validation.append(result)

    return {"schema_version": "short_70k_active_horizon_extension_v1", "report": "SHORT_70K_ACTIVE_HORIZON_EXTENSION", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"mechanisms": [item.name for item in mechanisms], "macro_states": list(macro), "horizons": list(HORIZONS), "selection": "train_only_per_symbol_mechanism_macro_with_extended_horizons", "target_bps_per_regime": TARGET_BPS, "no_promotion": True}, "selected_by_regime": selected_by_regime, "shortlist_by_regime": shortlist, "canonical_validation": validation, "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "separate research target, not an acceptance gate"}, "report_hash": canonical_hash({"selected": selected_by_regime, "validation": [(item.get("status"), item.get("mechanism_research", {}).get("regime"), item.get("mechanism_research", {}).get("horizon_bars")) for item in validation], "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=10)
    parser.add_argument("--top-per-regime", type=int, default=3)
    parser.add_argument("--save", default="analysis/reports/short_70k_active_horizon_extension_1h_730d_20260901.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), top_per_regime=max(1, int(args.top_per_regime)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for regime, choice in report["selected_by_regime"].items():
        print(regime, "h", choice.get("horizon_bars"), "full", choice.get("full", {}).get("trades"), round(float(choice.get("full", {}).get("net_bps") or 0.0), 1), "hold", round(float(choice.get("holdout", {}).get("net_bps") or 0.0), 1))
    for result in report["canonical_validation"]:
        full = result.get("pooled", {}).get("full", {}); meta = result.get("mechanism_research", {})
        print("canonical", meta.get("regime"), meta.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
