# -*- coding: utf-8 -*-
"""Research-only per-symbol mixed-horizon SHORT router.

Each symbol selects one pre-registered mechanism, macro state and horizon from
the training segment for each active regime.  Symbols are validated with their
own exact execution profile, then an explicit mixed-profile aggregate is
reported.  This is diagnostic research only; it never emits a bundle.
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
    summarize_rows,
)
from analysis.strategy_factory.short_70k_active_mechanism_expansion import (  # noqa: E402
    _macro,
    _mechanisms,
    _prep,
)
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = SHORT_ACTIVE_REGIMES
HORIZONS = (24, 48, 72, 96, 120, 144, 168, 192, 240, 288, 360)
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0
COST_BPS = 20.0


def _scope(frames: dict[str, pd.DataFrame], days: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(days))
    return start, start + (end - start) * 0.70, end


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, int(horizon)))


def _values(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int) -> list[float]:
    values: list[float] = []
    for timestamp in events:
        position = int(frame.index.get_loc(timestamp))
        if position + int(horizon) >= len(frame):
            continue
        entry = float(frame["open"].iloc[position + 1]); exit_price = float(frame["close"].iloc[position + int(horizon)])
        if np.isfinite(entry) and entry > 0.0 and np.isfinite(exit_price):
            values.append((entry - exit_price) / entry * 10_000.0 - COST_BPS)
    return values


def _stats(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float); array = array[np.isfinite(array)]
    if not len(array): return {"trades": 0, "net_bps": 0.0, "pf": None, "avg_bps": None}
    pos = float(array[array > 0.0].sum()); neg = float(-array[array < 0.0].sum())
    return {"trades": int(len(array)), "net_bps": float(array.sum()), "pf": float(pos / neg) if neg else None, "avg_bps": float(array.mean())}


def _profile(symbol: str, horizon: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id=f"closed_candle_next_open_short_mixed_{symbol}_h{int(horizon)}_v1", timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 10) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}
    tables = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    mechanisms = _mechanisms(); macro = _macro(frames); mechanism_map = {item.name: item for item in mechanisms}
    selections: dict[str, dict[str, Any]] = {}; validation: list[dict[str, Any]] = []

    for regime in REGIMES:
        selections[regime] = {}
        symbol_results: dict[str, dict[str, Any]] = {}
        aggregate_rows: list[dict[str, Any]] = []
        for symbol in SYMBOLS:
            frame = frames[symbol]; regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
            candidates: list[dict[str, Any]] = []
            for mechanism in mechanisms:
                base = mechanism.fn(frame).fillna(False).astype(bool) & regime_mask
                for state_name, state in macro.items():
                    signal = base & state.reindex(frame.index).fillna(False)
                    for horizon in HORIZONS:
                        events = _events(frame, signal, horizon, start, end)
                        train = [item for item in events if item < split]; holdout = [item for item in events if item >= split]
                        candidates.append({"mechanism": mechanism.name, "macro_state": state_name, "horizon_bars": int(horizon), "train": _stats(_values(frame, train, horizon)), "holdout": _stats(_values(frame, holdout, horizon)), "full": _stats(_values(frame, events, horizon)), "events": events})
            eligible = [item for item in candidates if int(item["train"]["trades"]) >= 10]
            pick = max(eligible or candidates, key=lambda item: float(item["train"].get("net_bps") or -1e18))
            selections[regime][symbol] = {key: pick[key] for key in ("mechanism", "macro_state", "horizon_bars", "train", "holdout", "full")}
            mechanism = mechanism_map[pick["mechanism"]]; state = macro[pick["macro_state"]].reindex(frame.index).fillna(False)
            signal = mechanism.fn(frame).fillna(False).astype(bool) & state & regime_mask & (frame.index >= start) & (frame.index < end)
            horizon = int(pick["horizon_bars"]); profile = _profile(symbol, horizon)
            spec = ExperimentSpec(experiment_id=f"short_70k_active_mixed_{regime}_{symbol}_h{horizon}", candidate_id="SHORT_70K_ACTIVE_MIXED_HORIZON_ROUTER", candidate_version="short_70k_active_mixed_horizon_router_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=(symbol,), execution_profile=profile, exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=canonical_hash({symbol: {"rows": len(frame), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()}}), context_snapshot_id=canonical_hash({"symbol": symbol, "mechanism": pick["mechanism"], "macro_state": pick["macro_state"]}), recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4))
            result = evaluate_experiment({symbol: frame}, {symbol: signal}, spec)
            result["mechanism_research"] = {"family": "mixed_horizon_symbol_router", "regime": regime, "symbol": symbol, "mechanism": pick["mechanism"], "macro_state": pick["macro_state"], "horizon_bars": horizon, "selection": "train_only_per_symbol_mechanism_macro_horizon", "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}
            symbol_results[symbol] = result; aggregate_rows.extend(result.get("trades", []))

        aggregate_rows.sort(key=lambda row: pd.Timestamp(row["signal_time"]))
        recent_cut = end - pd.Timedelta(days=120); holdout_cut = end - pd.Timedelta(days=max(1, int(round(scope_days * 0.30))))
        pooled = {"full": summarize_rows(aggregate_rows), "recent_120d": summarize_rows([row for row in aggregate_rows if pd.Timestamp(row["signal_time"]) >= recent_cut]), "holdout": summarize_rows([row for row in aggregate_rows if pd.Timestamp(row["signal_time"]) >= holdout_cut])}
        pooled["profile_type"] = "mixed_per_symbol_profiles"
        validation.append({"schema_version": "short_70k_active_mixed_horizon_result_v1", "status": "RESEARCH_MORE", "spec": {"regime": regime, "timeframe": "1h", "execution_contract": "per-symbol exact horizon; aggregate is report-only", "no_promotion": True}, "pooled": pooled, "per_symbol": symbol_results, "trades": aggregate_rows, "gates": {"mixed_profile_aggregate": "REPORT_ONLY", "requires_per_symbol_review": True}, "mechanism_research": {"family": "mixed_horizon_symbol_router", "regime": regime, "selected_by_symbol": selections[regime], "selection": "train_only_per_symbol_mechanism_macro_horizon", "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}})

    return {"schema_version": "short_70k_active_mixed_horizon_router_v1", "report": "SHORT_70K_ACTIVE_MIXED_HORIZON_ROUTER", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"mechanisms": [item.name for item in mechanisms], "macro_states": list(macro), "horizons": list(HORIZONS), "selection": "train_only_per_symbol_mechanism_macro_horizon", "aggregate": "report_only_mixed_profile", "target_bps_per_regime": TARGET_BPS, "no_promotion": True}, "selected_by_regime": selections, "canonical_validation": validation, "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "separate research target, not an acceptance gate"}, "report_hash": canonical_hash({"selected": selections, "validation": [(item.get("mechanism_research", {}).get("regime"), item.get("pooled", {}).get("full", {}).get("net_return_bps")) for item in validation]})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=10); parser.add_argument("--save", default="analysis/reports/short_70k_active_mixed_horizon_router_1h_730d_20260901.json"); args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs))); path = save_report(report, args.save); print(f"Saved: {path}")
    for item in report["canonical_validation"]:
        full = item["pooled"]["full"]; meta = item["mechanism_research"]; print(meta["regime"], full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), meta["selected_by_symbol"])


if __name__ == "__main__":
    main()
