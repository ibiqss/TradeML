# -*- coding: utf-8 -*-
"""Per-symbol adaptive macro router for regime-isolated SHORT research.

This is a deliberately bounded follow-up to the common router.  BTC, ETH and
SOL may use different *declared* mechanisms and macro states, but the choice is
made only on the training slice and the selected horizon is shared per regime.
The report is research-only: it does not create a candidate, shadow bundle or
live configuration.  The 70,000 bps target is evaluated independently for each
regime and is not pooled across regimes.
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
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_three_coin_macro_regime_router import (  # noqa: E402
    HORIZONS,
    MIN_TRAIN,
    REGIMES,
    SCOPE_DAYS,
    SYMBOLS,
    TARGET_BPS,
    _events,
    _macro_features,
    _prep,
    _scope,
    _stats,
    _values,
    _profile,
)
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import classify_regimes  # noqa: E402
from analysis.strategy_factory.short_70k_three_coin_regime_mechanism_search import _mechanisms  # noqa: E402
from analysis.strategy_factory.short_regime_scope import (  # noqa: E402
    SHORT_DECLARED_REGIMES,
    SHORT_EMPTY_SLOT_REGIMES,
)


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50, top_per_regime: int = 3) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}
    regime_tables = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    mechanisms = _mechanisms()
    mechanism_map = {item.name: item for item in mechanisms}
    macro = _macro_features(frames)

    # Cache causal event streams.  This keeps the adaptive search bounded while
    # ensuring every comparison uses the exact same closed-candle signal.
    cache: dict[tuple[str, str, str, str, int], list[pd.Timestamp]] = {}
    symbol_rows: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for symbol, frame in frames.items():
        for regime in REGIMES:
            regime_mask = regime_tables[symbol]["regime_id"].eq(regime).reindex(frame.index).fillna(False)
            for mechanism in mechanisms:
                base = mechanism.signal(frame).fillna(False).astype(bool)
                for state_name, state in macro.items():
                    signal = base & state.reindex(frame.index).fillna(False) & regime_mask
                    for horizon in HORIZONS:
                        events = _events(frame, signal, int(horizon), start, end)
                        cache[(symbol, regime, mechanism.name, state_name, int(horizon))] = events
                        train = [ts for ts in events if pd.Timestamp(ts) < split]
                        hold = [ts for ts in events if pd.Timestamp(ts) >= split]
                        symbol_rows.setdefault((symbol, regime, int(horizon)), []).append({
                            "symbol": symbol,
                            "regime": regime,
                            "mechanism": mechanism.name,
                            "macro_state": state_name,
                            "horizon_bars": int(horizon),
                            "train": _stats(_values(frame, train, int(horizon))),
                            "holdout": _stats(_values(frame, hold, int(horizon))),
                            "full": _stats(_values(frame, events, int(horizon))),
                            "signal_count": len(events),
                        })

    chosen_by_regime: dict[str, dict[str, Any]] = {}
    rankings: dict[str, list[dict[str, Any]]] = {regime: [] for regime in REGIMES}
    for regime in REGIMES:
        horizon_choices: list[dict[str, Any]] = []
        min_trades = MIN_TRAIN[regime]
        for horizon in HORIZONS:
            selected_symbols: dict[str, dict[str, Any]] = {}
            pooled_train: list[float] = []
            pooled_hold: list[float] = []
            pooled_full: list[float] = []
            for symbol in SYMBOLS:
                choices = [row for row in symbol_rows[(symbol, regime, int(horizon))] if int(row["train"].get("trades") or 0) >= max(3, min_trades // 2)]
                choices = choices or symbol_rows[(symbol, regime, int(horizon))]
                winner = max(choices, key=lambda row: float(row["train"].get("net_bps") or -1e18))
                selected_symbols[symbol] = winner
                # Re-read values from the cached event list so aggregate stats
                # are not accidentally double-counted from overlapping choices.
                events = cache[(symbol, regime, winner["mechanism"], winner["macro_state"], int(horizon))]
                train_events = [ts for ts in events if pd.Timestamp(ts) < split]
                hold_events = [ts for ts in events if pd.Timestamp(ts) >= split]
                pooled_train.extend(_values(frames[symbol], train_events, int(horizon)).tolist())
                pooled_hold.extend(_values(frames[symbol], hold_events, int(horizon)).tolist())
                pooled_full.extend(_values(frames[symbol], events, int(horizon)).tolist())
            train = _stats(np.asarray(pooled_train, dtype=float))
            hold = _stats(np.asarray(pooled_hold, dtype=float))
            full = _stats(np.asarray(pooled_full, dtype=float))
            score = float(train["net_bps"]) if int(train["trades"]) >= min_trades else -1e18
            horizon_choices.append({"regime": regime, "horizon_bars": int(horizon), "selected_by_symbol": selected_symbols, "train": train, "holdout": hold, "full": full, "selection_score": score})
        ranked = sorted(horizon_choices, key=lambda row: (-float(row["selection_score"]), int(row["horizon_bars"])))
        rankings[regime] = ranked
        chosen_by_regime[regime] = ranked[0] if ranked else {}

    data_snapshot = canonical_hash({symbol: {"rows": len(frames[symbol]), "start": frames[symbol].index.min().isoformat(), "end": frames[symbol].index.max().isoformat()} for symbol in SYMBOLS})
    context_snapshot = canonical_hash({"macro_states": list(macro), "mechanisms": [item.name for item in mechanisms], "oi_sources": {symbol: frames[symbol].attrs.get("oi_source", "unknown") for symbol in SYMBOLS}})
    canonical: list[dict[str, Any]] = []
    for regime in REGIMES:
        choice = chosen_by_regime.get(regime, {})
        horizon = int(choice.get("horizon_bars") or 48)
        selected = choice.get("selected_by_symbol") or {}
        signals: dict[str, pd.Series] = {}
        for symbol, frame in frames.items():
            pick = selected.get(symbol)
            signal = pd.Series(False, index=frame.index)
            if pick:
                mechanism = mechanism_map[pick["mechanism"]]
                state = macro[pick["macro_state"]].reindex(frame.index).fillna(False)
                regime_mask = regime_tables[symbol]["regime_id"].eq(regime).reindex(frame.index).fillna(False)
                signal = mechanism.signal(frame).fillna(False).astype(bool) & state & regime_mask & (frame.index >= start) & (frame.index < end)
            signals[symbol] = signal.astype(bool)
        spec = ExperimentSpec(
            experiment_id=f"short_70k_three_coin_adaptive_macro_{regime.lower()}_h{horizon}",
            candidate_id="SHORT_70K_THREE_COIN_ADAPTIVE_MACRO_REGIME_RESEARCH",
            candidate_version="short_70k_three_coin_adaptive_macro_regime_v1",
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
            "family": "per_symbol_adaptive_mechanism_macro_router",
            "selected_by_symbol": {symbol: {"mechanism": item.get("mechanism"), "macro_state": item.get("macro_state")} for symbol, item in selected.items()},
            "regime": regime,
            "horizon_bars": horizon,
            "selection": "per_symbol_mechanism_and_macro_selected_on_train_only_shared_regime_horizon",
            "target_net_return_bps": TARGET_BPS,
            "target_is_not_acceptance_gate": True,
            "overfit_caveat": "per-symbol routing is more flexible than the common router; require holdout and controls before any observation decision",
        }
        canonical.append(result)

    return {
        "schema_version": "short_70k_three_coin_adaptive_macro_regime_router_v1",
        "report": "SHORT_70K_THREE_COIN_ADAPTIVE_MACRO_REGIME_ROUTER",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES), "declared_regimes": list(SHORT_DECLARED_REGIMES), "empty_slot_regimes": list(SHORT_EMPTY_SLOT_REGIMES)},
        "search_policy": {"mechanisms": [item.name for item in mechanisms], "macro_states": list(macro), "horizons": list(HORIZONS), "selection": "per_symbol_mechanism_macro_train_only_shared_horizon_per_regime", "target_bps_per_regime": TARGET_BPS, "min_train_trades": MIN_TRAIN, "no_promotion": True},
        "selected_by_regime": chosen_by_regime,
        "rank_by_regime": {regime: values[: max(1, int(top_per_regime))] for regime, values in rankings.items()},
        "canonical_validation": canonical,
        "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "separate research target for each regime, not a pooled total"},
        "report_hash": canonical_hash({"selected": chosen_by_regime, "canonical": [(x.get("status"), x.get("mechanism_research", {}).get("regime")) for x in canonical], "data_snapshot": data_snapshot}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--top-per-regime", type=int, default=3)
    parser.add_argument("--random-runs", type=int, default=50)
    parser.add_argument("--save", default="analysis/reports/short_70k_three_coin_adaptive_macro_regime_router_1h_730d_20260901.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), top_per_regime=max(1, int(args.top_per_regime)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for regime, item in report["selected_by_regime"].items():
        print(regime, item.get("horizon_bars"), item.get("full", {}).get("trades"), round(float(item.get("full", {}).get("net_bps") or 0.0), 1), "hold", round(float(item.get("holdout", {}).get("net_bps") or 0.0), 1), {s: {"mechanism": v.get("mechanism"), "macro": v.get("macro_state")} for s, v in (item.get("selected_by_symbol") or {}).items()})
    for result in report["canonical_validation"]:
        full = result.get("pooled", {}).get("full", {}) if isinstance(result.get("pooled"), dict) else {}
        meta = result.get("mechanism_research", {})
        print("canonical", meta.get("regime"), meta.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
