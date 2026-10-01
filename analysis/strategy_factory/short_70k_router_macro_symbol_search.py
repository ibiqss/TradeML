# -*- coding: utf-8 -*-
"""Train-only per-symbol macro-state selection for the SHORT router.

BTC, ETH and SOL need not respond identically to the same market backdrop.  A
small pre-registered set of BTC/peer states is selected independently for each
symbol on the train partition, then the routed stream is contract-validated.
This is research-only; it cannot create or promote a strategy candidate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, replay_events, save_report, summarize_rows  # noqa: E402
from analysis.strategy_factory.short_70k_router_feature_filter_search import _base_signal, _scope  # noqa: E402
from analysis.strategy_factory.short_70k_union_portfolio_research import _families  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZON = 48
SCOPE_DAYS = 730


def _macro_features(frames: dict[str, pd.DataFrame]) -> dict[str, pd.Series]:
    returns24 = pd.DataFrame({symbol: frame["close"].pct_change(24) for symbol, frame in frames.items()})
    returns96 = pd.DataFrame({symbol: frame["close"].pct_change(96) for symbol, frame in frames.items()})
    breadth = returns24.lt(0.0).sum(axis=1)
    btc = frames["BTC"]
    bidx = btc.index
    r24 = returns24["BTC"].reindex(bidx)
    r96 = returns96["BTC"].reindex(bidx)
    close = pd.to_numeric(btc["close"], errors="coerce")
    ema24 = pd.to_numeric(btc["ema24"], errors="coerce")
    ema96 = pd.to_numeric(btc["ema96"], errors="coerce")
    bd = breadth.reindex(bidx)
    return {
        "none": pd.Series(True, index=bidx),
        "macro_bear_24": r24.le(0.0) & close.lt(ema24),
        "macro_bear_96": r96.le(0.0) & close.lt(ema96),
        "macro_bear_breadth2": r96.le(0.0) & close.lt(ema96) & bd.ge(2),
        "macro_bear_breadth3": r24.le(0.0) & bd.ge(3),
        "btc_weakening": r24.diff(6).lt(0.0) & close.lt(ema24),
        "breadth_expanding": bd.ge(2) & bd.diff(6).ge(0.0),
        "eth_sol_both_down": returns24["ETH"].reindex(bidx).le(0.0) & returns24["SOL"].reindex(bidx).le(0.0),
    }


def _profile() -> ExecutionProfile:
    return ExecutionProfile(profile_id="closed_candle_next_open_short_router_macro_symbol_v1", timeframe="1h", horizon_bars=HORIZON, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_start, split, scope_end = _scope(frames, scope_days)
    router_path = Path("analysis/reports/short_70k_symbol_family_router_search_1h_730d_20260831.json")
    router = json.loads(router_path.read_text(encoding="utf-8"))
    selected_families = router.get("selected_family_by_symbol") or {}
    families = {family.name: family for family in _families()}
    macro = _macro_features(frames)
    profile = _profile()
    selected: dict[str, dict[str, Any]] = {}
    rankings: dict[str, list[dict[str, Any]]] = {}
    for symbol, frame in frames.items():
        family = families[str(selected_families[symbol])]
        base = _base_signal(frame, family)
        candidates: list[dict[str, Any]] = []
        for name, state in macro.items():
            state_local = state.reindex(frame.index).fillna(False)
            signal = base & state_local & (frame.index >= scope_start) & (frame.index <= scope_end)
            positions = [int(frame.index.get_loc(ts)) for ts in non_overlapping_event_index(frame, signal, HORIZON)]
            rows = replay_events(frame, positions, side="SHORT", profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), timeframe="1h")
            train = [row for row in rows if pd.Timestamp(row["signal_time"]) < split]
            stats = summarize_rows(train)
            candidates.append({"state": name, "train": stats, "full": summarize_rows(rows), "signal_count": int(signal.sum())})
        eligible = [x for x in candidates if int(x["train"].get("trade_count") or 0) >= 20]
        winner = max(eligible or candidates, key=lambda x: float(x["train"].get("net_return_bps") or -1e18))
        selected[symbol] = winner
        rankings[symbol] = sorted(candidates, key=lambda x: float(x["train"].get("net_return_bps") or -1e18), reverse=True)

    signals: dict[str, pd.Series] = {}
    for symbol, frame in frames.items():
        family = families[str(selected_families[symbol])]
        state = macro[selected[symbol]["state"]].reindex(frame.index).fillna(False)
        signals[symbol] = (_base_signal(frame, family) & state & (frame.index >= scope_start) & (frame.index <= scope_end)).fillna(False).astype(bool)

    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({"macro_states": list(macro), "oi_sources": {s: f.attrs.get("oi_source", "unknown") for s, f in frames.items()}})
    spec = ExperimentSpec(experiment_id="short_70k_router_macro_symbol_contract", candidate_id="SHORT_70K_ROUTER_MACRO_SYMBOL_RESEARCH", candidate_version="short_70k_router_macro_symbol_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id="SIDEWAYS_LOWVOL", symbols=SYMBOLS, execution_profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)))
    validation = evaluate_experiment(frames, signals, spec)
    validation["mechanism_research"] = {"family": "frozen_symbol_router_plus_train_selected_macro_state", "router_artifact": router_path.as_posix(), "selected_family_by_symbol": selected_families, "selected_macro_state_by_symbol": {s: x["state"] for s, x in selected.items()}, "selection": "train_only_one_macro_state_per_symbol_minimum_20_events", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
    return {"schema_version": "short_70k_router_macro_symbol_search_v1", "report": "SHORT_70K_ROUTER_MACRO_SYMBOL_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "train_end": split.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))}, "router_selection": {"source_artifact": router_path.as_posix(), "selected_family_by_symbol": selected_families, "selection_not_repeated": True}, "macro_states": list(macro), "selected_macro_state_by_symbol": {s: x["state"] for s, x in selected.items()}, "train_rank_by_symbol": rankings, "contract_validation": validation, "report_hash": canonical_hash({"selected": selected, "validation": validation, "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=50)
    parser.add_argument("--save", default="analysis/reports/short_70k_router_macro_symbol_search_1h_730d_20260831.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    full = report["contract_validation"].get("pooled", {}).get("full", {})
    print(f"Saved: {path} | full={full.get('trade_count')} net={round(float(full.get('net_return_bps') or 0.0), 1)} status={report['contract_validation'].get('status')}")
    print("selected:", json.dumps(report["selected_macro_state_by_symbol"], default=str))


if __name__ == "__main__":
    main()
