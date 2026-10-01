# -*- coding: utf-8 -*-
"""Bounded macro-context router for three-coin SHORT regime research.

This lab asks a deliberately narrow question: after a regime and a causal
price/flow mechanism have been declared, does a *train-only* BTC/ETH/SOL
macro-context gate make the same mechanism more useful?  The regime target is
70,000 bps **per regime**, never a pooled total.  No candidate, active config,
or shadow bundle is written by this module.

The screen is exploratory, but the reported top rows are replayed through the
contract evaluator with the exact same signal, scope and horizon.  This keeps
the screen honest without turning the dashboard into an optimizer.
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
from analysis.strategy_factory.short_70k_macro_family_router_search import _macro_features  # noqa: E402
from analysis.strategy_factory.short_70k_three_coin_regime_mechanism_search import (  # noqa: E402
    _mechanisms,
    _prep,
)
from analysis.strategy_factory.short_regime_scope import (  # noqa: E402
    SHORT_ACTIVE_REGIMES,
    SHORT_DECLARED_REGIMES,
    SHORT_EMPTY_SLOT_REGIMES,
)


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = SHORT_ACTIVE_REGIMES
HORIZONS = (12, 24, 48, 72, 96, 120, 144)
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0
MIN_TRAIN = {"SIDEWAYS_LOWVOL": 20, "TRANSITION": 20, "SIDEWAYS_SHOCK": 5, "HIGH_VOL_TREND": 5}


def _scope(frames: dict[str, pd.DataFrame], scope_days: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = start + (end - start) * 0.70
    return start, split, end


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_three_coin_macro_regime_h{int(horizon)}_v1",
        timeframe="1h",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
        entry_latency_bars=0,
    )


def _values(frame: pd.DataFrame, events: list[pd.Timestamp] | pd.Index, horizon: int) -> np.ndarray:
    if len(events) == 0:
        return np.asarray([], dtype=float)
    positions = np.asarray([int(frame.index.get_loc(item)) for item in events], dtype=int)
    valid_positions = positions[(positions + int(horizon)) < len(frame)]
    if len(valid_positions) == 0:
        return np.asarray([], dtype=float)
    entry = pd.to_numeric(frame["open"].iloc[valid_positions + 1], errors="coerce").to_numpy(dtype=float)
    exit_price = pd.to_numeric(frame["close"].iloc[valid_positions + int(horizon)], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(entry) & (entry > 0.0) & np.isfinite(exit_price)
    return ((entry[valid] - exit_price[valid]) / entry[valid] * 10000.0) - 20.0


def _stats(values: np.ndarray) -> dict[str, Any]:
    if not len(values):
        return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None, "win_rate": None}
    wins = float(values[values > 0.0].sum())
    losses = float(-values[values < 0.0].sum())
    curve = np.cumsum(values)
    drawdown = np.maximum.accumulate(curve) - curve
    return {
        "trades": int(len(values)),
        "net_bps": float(values.sum()),
        "avg_bps": float(values.mean()),
        "pf": float(wins / losses) if losses > 0.0 else None,
        "win_rate": float((values > 0.0).mean()),
        "max_dd_bps": float(drawdown.max()) if len(drawdown) else 0.0,
    }


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.fillna(False).astype(bool) & (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, int(horizon)))


def run(*, scope_days: int = SCOPE_DAYS, top_per_regime: int = 3, random_runs: int = 50) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}
    regime_tables = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    mechanisms = _mechanisms()
    macro = _macro_features(frames)
    # All feature choices are declared before ranking.  ``none`` is retained
    # as a control so the router cannot manufacture a macro edge by force.
    macro_names = tuple(macro)

    screens: dict[str, list[dict[str, Any]]] = {regime: [] for regime in REGIMES}
    signal_cache: dict[tuple[str, str, str, int], dict[str, list[pd.Timestamp]]] = {}
    for mechanism in mechanisms:
        for state_name, state in macro.items():
            for regime in REGIMES:
                for horizon in HORIZONS:
                    train_values: list[float] = []
                    hold_values: list[float] = []
                    full_values: list[float] = []
                    counts: dict[str, int] = {}
                    per_symbol_events: dict[str, list[pd.Timestamp]] = {}
                    for symbol, frame in frames.items():
                        state_mask = state.reindex(frame.index).fillna(False)
                        regime_mask = regime_tables[symbol]["regime_id"].eq(regime).reindex(frame.index).fillna(False)
                        signal = mechanism.signal(frame).fillna(False).astype(bool) & state_mask & regime_mask
                        events = _events(frame, signal, horizon, start, end)
                        train_events = [ts for ts in events if pd.Timestamp(ts) < split]
                        hold_events = [ts for ts in events if pd.Timestamp(ts) >= split]
                        per_symbol_events[symbol] = events
                        counts[symbol] = len(events)
                        train_values.extend(_values(frame, train_events, horizon).tolist())
                        hold_values.extend(_values(frame, hold_events, horizon).tolist())
                        full_values.extend(_values(frame, events, horizon).tolist())
                    train = _stats(np.asarray(train_values, dtype=float))
                    hold = _stats(np.asarray(hold_values, dtype=float))
                    full = _stats(np.asarray(full_values, dtype=float))
                    key = (regime, mechanism.name, state_name, int(horizon))
                    signal_cache[key] = per_symbol_events
                    screens[regime].append({
                        "regime": regime,
                        "mechanism": mechanism.name,
                        "description": mechanism.description,
                        "macro_state": state_name,
                        "horizon_bars": int(horizon),
                        "signal_counts": counts,
                        "train": train,
                        "holdout": hold,
                        "full": full,
                        "selection_score": float(train["net_bps"]) if int(train["trades"]) >= MIN_TRAIN[regime] else -1e18,
                    })

    top_by_regime: dict[str, list[dict[str, Any]]] = {}
    for regime, items in screens.items():
        ranked = sorted(items, key=lambda item: (-float(item["selection_score"]), item["mechanism"], item["macro_state"], int(item["horizon_bars"])))
        top_by_regime[regime] = ranked[: max(1, int(top_per_regime))]

    mechanism_map = {item.name: item for item in mechanisms}
    data_snapshot = canonical_hash({symbol: {"rows": len(frames[symbol]), "start": frames[symbol].index.min().isoformat(), "end": frames[symbol].index.max().isoformat()} for symbol in SYMBOLS})
    context_snapshot = canonical_hash({"macro_states": list(macro_names), "mechanisms": [item.name for item in mechanisms], "oi_sources": {symbol: frames[symbol].attrs.get("oi_source", "unknown") for symbol in SYMBOLS}})
    canonical: list[dict[str, Any]] = []
    for regime, candidates in top_by_regime.items():
        for candidate in candidates:
            mechanism = mechanism_map[candidate["mechanism"]]
            state = macro[candidate["macro_state"]]
            horizon = int(candidate["horizon_bars"])
            signals = {}
            for symbol, frame in frames.items():
                regime_mask = regime_tables[symbol]["regime_id"].eq(regime).reindex(frame.index).fillna(False)
                signals[symbol] = (mechanism.signal(frame).fillna(False).astype(bool) & state.reindex(frame.index).fillna(False) & regime_mask & (frame.index >= start) & (frame.index < end)).astype(bool)
            spec = ExperimentSpec(
                experiment_id=f"short_70k_three_coin_macro_{regime.lower()}_{mechanism.name}_{candidate['macro_state']}_h{horizon}",
                candidate_id="SHORT_70K_THREE_COIN_MACRO_REGIME_RESEARCH",
                candidate_version="short_70k_three_coin_macro_regime_v1",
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
                "family": mechanism.name,
                "description": mechanism.description,
                "macro_state": candidate["macro_state"],
                "regime": regime,
                "horizon_bars": horizon,
                "selection": "common_mechanism_macro_state_horizon_selected_on_pooled_train_only",
                "target_net_return_bps": TARGET_BPS,
                "target_is_not_acceptance_gate": True,
            }
            canonical.append(result)

    selected = {regime: (items[0] if items else {}) for regime, items in top_by_regime.items()}
    return {
        "schema_version": "short_70k_three_coin_macro_regime_router_v1",
        "report": "SHORT_70K_THREE_COIN_MACRO_REGIME_ROUTER",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES), "declared_regimes": list(SHORT_DECLARED_REGIMES), "empty_slot_regimes": list(SHORT_EMPTY_SLOT_REGIMES)},
        "search_policy": {"mechanisms": [item.name for item in mechanisms], "macro_states": list(macro_names), "horizons": list(HORIZONS), "selection": "pooled_train_only_common_mechanism_macro_horizon", "target_bps_per_regime": TARGET_BPS, "min_train_trades": MIN_TRAIN, "no_promotion": True},
        "selected_by_regime": selected,
        "screen_top_by_regime": top_by_regime,
        "canonical_validation": canonical,
        "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "separate research target for each regime, not an acceptance gate"},
        "report_hash": canonical_hash({"selected": selected, "canonical": [(x.get("status"), x.get("mechanism_research", {}).get("regime"), x.get("mechanism_research", {}).get("mechanism"), x.get("mechanism_research", {}).get("macro_state")) for x in canonical], "data_snapshot": data_snapshot}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--top-per-regime", type=int, default=3)
    parser.add_argument("--random-runs", type=int, default=50)
    parser.add_argument("--save", default="analysis/reports/short_70k_three_coin_macro_regime_router_1h_730d_20260901.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), top_per_regime=max(1, int(args.top_per_regime)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for regime, item in report["selected_by_regime"].items():
        print(regime, item.get("mechanism"), item.get("macro_state"), item.get("horizon_bars"), item.get("full", {}).get("trades"), round(float(item.get("full", {}).get("net_bps") or 0.0), 1), "hold", round(float(item.get("holdout", {}).get("net_bps") or 0.0), 1))
    for result in report["canonical_validation"]:
        full = result.get("pooled", {}).get("full", {}) if isinstance(result.get("pooled"), dict) else {}
        meta = result.get("mechanism_research", {})
        print("canonical", meta.get("regime"), meta.get("mechanism"), meta.get("macro_state"), meta.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
