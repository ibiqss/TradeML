# -*- coding: utf-8 -*-
"""Train-only macro-state × mechanism-family router for SHORT research.

This is the widest bounded router tested so far: it may choose one already
declared SHORT family and one already declared BTC/peer macro state per coin.
Both choices are made from train trades only; the final stream is evaluated by
the canonical contract.  It is deliberately research-only and cannot promote
or write runtime configuration.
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
    idx = btc.index
    r24 = returns24["BTC"].reindex(idx)
    r96 = returns96["BTC"].reindex(idx)
    close = pd.to_numeric(btc["close"], errors="coerce")
    ema24 = pd.to_numeric(btc["ema24"], errors="coerce")
    ema96 = pd.to_numeric(btc["ema96"], errors="coerce")
    bd = breadth.reindex(idx)
    return {
        "none": pd.Series(True, index=idx),
        "macro_bear_24": r24.le(0.0) & close.lt(ema24),
        "macro_bear_96": r96.le(0.0) & close.lt(ema96),
        "macro_bear_breadth2": r96.le(0.0) & close.lt(ema96) & bd.ge(2),
        "macro_bear_breadth3": r24.le(0.0) & bd.ge(3),
        "btc_weakening": r24.diff(6).lt(0.0) & close.lt(ema24),
        "breadth_expanding": bd.ge(2) & bd.diff(6).ge(0.0),
        "eth_sol_both_down": returns24["ETH"].reindex(idx).le(0.0) & returns24["SOL"].reindex(idx).le(0.0),
    }


def _profile() -> ExecutionProfile:
    return ExecutionProfile(profile_id="closed_candle_next_open_short_macro_family_router_v1", timeframe="1h", horizon_bars=HORIZON, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def _rows(frame: pd.DataFrame, family: Any, signal: pd.Series, symbol: str, profile: ExecutionProfile) -> list[dict[str, Any]]:
    positions = [int(frame.index.get_loc(ts)) for ts in non_overlapping_event_index(frame, signal, HORIZON)]
    rows = replay_events(frame, positions, side="SHORT", profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), timeframe="1h")
    for row in rows:
        row.update({"symbol": symbol, "family": family.name, "regime_id": family.regime})
    return rows


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_start, split, scope_end = _scope(frames, scope_days)
    families = {family.name: family for family in _families()}
    macro = _macro_features(frames)
    profile = _profile()
    selected: dict[str, dict[str, Any]] = {}
    rankings: dict[str, list[dict[str, Any]]] = {}
    for symbol, frame in frames.items():
        candidates: list[dict[str, Any]] = []
        for family in families.values():
            local = _base_signal(frame, family)
            for state_name, state in macro.items():
                signal = local & state.reindex(frame.index).fillna(False) & (frame.index >= scope_start) & (frame.index <= scope_end)
                rows = _rows(frame, family, signal, symbol, profile)
                train = [r for r in rows if pd.Timestamp(r["signal_time"]) < split]
                candidates.append({"family": family.name, "macro_state": state_name, "train": summarize_rows(train), "full": summarize_rows(rows), "signal_count": int(signal.sum())})
        eligible = [x for x in candidates if int(x["train"].get("trade_count") or 0) >= 20]
        winner = max(eligible or candidates, key=lambda x: float(x["train"].get("net_return_bps") or -1e18))
        selected[symbol] = winner
        rankings[symbol] = sorted(candidates, key=lambda x: float(x["train"].get("net_return_bps") or -1e18), reverse=True)[:100]

    signals: dict[str, pd.Series] = {}
    for symbol, frame in frames.items():
        choice = selected[symbol]
        family = families[choice["family"]]
        state = macro[choice["macro_state"]].reindex(frame.index).fillna(False)
        signals[symbol] = (_base_signal(frame, family) & state & (frame.index >= scope_start) & (frame.index <= scope_end)).fillna(False).astype(bool)

    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({"macro_states": list(macro), "family_set": list(families), "oi_sources": {s: f.attrs.get("oi_source", "unknown") for s, f in frames.items()}})
    # The selected families in this bounded router are all declared low-vol
    # mechanisms; the macro state is an overlay, not a new regime identifier.
    spec = ExperimentSpec(experiment_id="short_70k_macro_family_router_contract", candidate_id="SHORT_70K_MACRO_FAMILY_ROUTER_RESEARCH", candidate_version="short_70k_macro_family_router_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id="SIDEWAYS_LOWVOL", symbols=SYMBOLS, execution_profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)))
    validation = evaluate_experiment(frames, signals, spec)
    validation["mechanism_research"] = {"family": "train_selected_macro_state_x_declared_short_family", "selected_family_macro_by_symbol": {s: {"family": x["family"], "macro_state": x["macro_state"]} for s, x in selected.items()}, "selection": "train_only_one_family_and_macro_state_per_symbol_minimum_20_events", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
    return {"schema_version": "short_70k_macro_family_router_search_v1", "report": "SHORT_70K_MACRO_FAMILY_ROUTER_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "train_end": split.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))}, "family_set": list(families), "macro_states": list(macro), "selected_family_macro_by_symbol": {s: {"family": x["family"], "macro_state": x["macro_state"]} for s, x in selected.items()}, "train_rank_by_symbol": rankings, "contract_validation": validation, "report_hash": canonical_hash({"selected": selected, "validation": validation, "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=50)
    parser.add_argument("--save", default="analysis/reports/short_70k_macro_family_router_search_1h_730d_20260831.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    full = report["contract_validation"].get("pooled", {}).get("full", {})
    print(f"Saved: {path} | full={full.get('trade_count')} net={round(float(full.get('net_return_bps') or 0.0), 1)} status={report['contract_validation'].get('status')}")
    print("selected:", json.dumps(report["selected_family_macro_by_symbol"], default=str))


if __name__ == "__main__":
    main()
