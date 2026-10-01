# -*- coding: utf-8 -*-
"""Compare train-only selection objectives for the frozen SHORT family pool.

The family set and execution contract remain unchanged.  Only the objective
used to select one family per symbol on the first 70% is varied.  Each routed
stream is then validated by the canonical evaluator; this prevents confusing a
different router objective with a new alpha mechanism.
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
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, replay_events, save_report, summarize_rows  # noqa: E402
from analysis.strategy_factory.short_70k_union_portfolio_research import _families  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "SIDEWAYS_LOWVOL"
SCOPE_DAYS = 730
HORIZON = 48
OBJECTIVES = ("net_return_bps", "avg_return_bps", "pf", "win_rate", "mfe_minus_mae")


def _scope(frames: dict[str, pd.DataFrame], scope_days: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = start + (end - start) * 0.70
    for frame in frames.values():
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            scoped = table.copy()
            scoped.loc[(scoped.index < start) | (scoped.index > end), "regime_id"] = "OUT_OF_SCOPE"
            frame.attrs["_contract_regime_table"] = scoped
    return start, split, end


def _profile() -> ExecutionProfile:
    return ExecutionProfile(profile_id="closed_candle_next_open_short_router_objective_v1", timeframe="1h", horizon_bars=HORIZON, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def _rows(frame: pd.DataFrame, symbol: str, family: Any, profile: ExecutionProfile) -> list[dict[str, Any]]:
    regime = frame.attrs["_contract_regime_table"]["regime_id"].reindex(frame.index).eq(family.regime).fillna(False)
    signal = family.signal(frame).fillna(False).astype(bool) & regime
    events = non_overlapping_event_index(frame, signal, HORIZON)
    positions = [int(frame.index.get_loc(ts)) for ts in events]
    values = replay_events(frame, positions, side="SHORT", profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), timeframe="1h")
    for row in values:
        row["symbol"] = symbol
        row["family"] = family.name
        row["regime_id"] = family.regime
    return values


def _objective(rows: list[dict[str, Any]], name: str) -> float:
    train = [row for row in rows if row["_train"]]
    stats = summarize_rows(train)
    if name == "net_return_bps":
        return float(stats.get("net_return_bps") or -1e18)
    if name == "avg_return_bps":
        return float(stats.get("net_return_bps") or -1e18) / max(1, int(stats.get("trade_count") or 0))
    if name == "pf":
        value = stats.get("pf")
        return float(value) if value is not None and np.isfinite(float(value)) and int(stats.get("trade_count") or 0) >= 20 else -1e18
    if name == "win_rate":
        return float(stats.get("positive_trades") or 0) / max(1, int(stats.get("trade_count") or 0)) if int(stats.get("trade_count") or 0) >= 20 else -1e18
    return float(stats.get("avg_mfe_bps") or 0.0) + float(stats.get("avg_mae_bps") or 0.0)


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 20) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_start, split, scope_end = _scope(frames, scope_days)
    profile = _profile(); families = _families()
    rows_by_family: dict[str, list[dict[str, Any]]] = {family.name: [] for family in families}
    for family in families:
        for symbol, frame in frames.items():
            rows_by_family[family.name].extend(_rows(frame, symbol, family, profile))
    for rows in rows_by_family.values():
        for row in rows:
            row["_train"] = pd.Timestamp(row["signal_time"]) < split
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "selection": "router_objective_v1"} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    for objective in OBJECTIVES:
        selected: dict[str, str] = {}; ranking: dict[str, list[dict[str, Any]]] = {}
        for symbol in SYMBOLS:
            candidates: list[dict[str, Any]] = []
            for family in families:
                own = [dict(row) for row in rows_by_family[family.name] if row["symbol"] == symbol]
                stats = summarize_rows([row for row in own if row["_train"]])
                score = _objective(own, objective)
                candidates.append({"family": family.name, "score": score, "train": stats, "full": summarize_rows(own), "train_rows": len([row for row in own if row["_train"]])})
            eligible = [item for item in candidates if int(item["train_rows"]) >= 20]
            winner = max(eligible or candidates, key=lambda item: float(item["score"]))
            selected[symbol] = str(winner["family"])
            ranking[symbol] = sorted(candidates, key=lambda item: float(item["score"]), reverse=True)
        signals = {symbol: next(family.signal(frames[symbol]).fillna(False).astype(bool) for family in families if family.name == selected[symbol]) for symbol in SYMBOLS}
        spec = ExperimentSpec(experiment_id=f"short_70k_router_objective_{objective}", candidate_id="SHORT_70K_ROUTER_OBJECTIVE_RESEARCH", candidate_version="short_70k_router_objective_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=REGIME, symbols=SYMBOLS, execution_profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)))
        validation = evaluate_experiment(frames, signals, spec)
        validation["mechanism_research"] = {"family": "symbol_family_router", "selection_objective": objective, "selected_family_by_symbol": selected, "selection": "train_only_minimum_20_events", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
        results.append({"selection_objective": objective, "selected_family_by_symbol": selected, "train_rank_by_symbol": ranking, "contract_validation": validation})
        full = validation.get("pooled", {}).get("full", {}); print(objective, selected, full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), validation.get("status"))
    return {"schema_version": "short_70k_router_objective_search_v1", "report": "SHORT_70K_ROUTER_OBJECTIVE_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "train_end": split.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))}, "family_pool": [family.name for family in families], "objectives": list(OBJECTIVES), "results": results, "report_hash": canonical_hash({"results": results, "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=20); parser.add_argument("--save", default="analysis/reports/short_70k_router_objective_search_1h_730d_20260831.json"); args = parser.parse_args(); report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs))); path = save_report(report, args.save); print(f"Saved: {path}")


if __name__ == "__main__":
    main()
