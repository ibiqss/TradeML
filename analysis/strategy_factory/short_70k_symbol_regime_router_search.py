# -*- coding: utf-8 -*-
"""Train-only per-symbol/per-regime SHORT family router.

This is a bounded portfolio experiment.  The eight pre-registered 1H family
definitions are unchanged; only the routing policy differs.  For each
symbol/regime pair, one family is selected on the train portion, then all
selected streams are combined under one-position-per-symbol.  The aggregate
stream is sent through the contract evaluator with ``ALL_CONTEXT`` so its
controls cover the actual mixed-regime signal, not a hand-waved subset.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash
from analysis.strategy_factory.event_study_core import non_overlapping_event_index
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, replay_events, save_report, summarize_rows
from analysis.strategy_factory.short_70k_union_portfolio_research import _families


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK", "HIGH_VOL_TREND", "TRANSITION")
SCOPE_DAYS = 730
HORIZON = 48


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


def _regime_mask(frame: pd.DataFrame, regime: str) -> pd.Series:
    table = frame.attrs.get("_contract_regime_table")
    if not isinstance(table, pd.DataFrame):
        return pd.Series(False, index=frame.index)
    return table["regime_id"].reindex(frame.index).eq(regime).fillna(False)


def _profile() -> ExecutionProfile:
    return ExecutionProfile(profile_id="closed_candle_next_open_short_symbol_regime_router_v1", timeframe="1h", horizon_bars=HORIZON, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def _family_rows(frames: dict[str, pd.DataFrame], families: tuple[Any, ...], profile: ExecutionProfile) -> dict[tuple[str, str], list[dict[str, Any]]]:
    rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for family in families:
        for symbol, frame in frames.items():
            mask = family.signal(frame).fillna(False).astype(bool) & _regime_mask(frame, family.regime)
            signal = pd.Series(False, index=frame.index)
            signal.loc[mask] = True
            selected = non_overlapping_event_index(frame, signal, HORIZON)
            indices = [int(frame.index.get_loc(ts)) for ts in selected]
            replayed = replay_events(frame, indices, side="SHORT", profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), timeframe="1h")
            key = (symbol, family.regime)
            rows.setdefault(key, [])
            for row in replayed:
                row["symbol"] = symbol
                row["family"] = family.name
                row["regime_id"] = family.regime
                rows[key].append(row)
    for key in rows:
        rows[key].sort(key=lambda r: pd.Timestamp(r["signal_time"]))
    return rows


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return summarize_rows(rows)


def _select(rows: dict[tuple[str, str], list[dict[str, Any]]], families: tuple[Any, ...], split: pd.Timestamp) -> tuple[dict[str, dict[str, str | None]], dict[str, list[dict[str, Any]]]]:
    by_regime = {regime: [f for f in families if f.regime == regime] for regime in REGIMES}
    selected: dict[str, dict[str, str | None]] = {symbol: {} for symbol in SYMBOLS}
    ranking: dict[str, list[dict[str, Any]]] = {symbol: [] for symbol in SYMBOLS}
    for symbol in SYMBOLS:
        for regime in REGIMES:
            choices = []
            for family in by_regime.get(regime, []):
                own = rows.get((symbol, regime), [])
                family_rows = [r for r in own if r["family"] == family.name]
                train = [r for r in family_rows if pd.Timestamp(r["signal_time"]) < split]
                choices.append({"family": family.name, "regime": regime, "train": _stats(train), "full": _stats(family_rows), "train_rows": len(train)})
            if not choices:
                selected[symbol][regime] = None
                continue
            eligible = [c for c in choices if int(c["train"].get("trade_count") or 0) >= 10]
            winner = max(eligible or choices, key=lambda c: float(c["train"].get("net_return_bps") or -1e18))
            selected[symbol][regime] = str(winner["family"])
            ranking[symbol].extend(sorted(choices, key=lambda c: float(c["train"].get("net_return_bps") or -1e18), reverse=True))
    return selected, ranking


def _route(rows: dict[tuple[str, str], list[dict[str, Any]]], selected: dict[str, dict[str, str | None]]) -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        candidates = []
        for regime, family in selected[symbol].items():
            if family is None:
                continue
            candidates.extend(r for r in rows.get((symbol, regime), []) if r["family"] == family)
        candidates.sort(key=lambda r: (pd.Timestamp(r["signal_time"]), str(r["family"])))
        last_exit = pd.Timestamp.min.tz_localize("UTC")
        for row in candidates:
            when = pd.Timestamp(row["signal_time"])
            if when.tzinfo is None:
                when = when.tz_localize("UTC")
            if when < last_exit:
                continue
            all_rows.append(row)
            last_exit = when + pd.Timedelta(hours=HORIZON)
    return sorted(all_rows, key=lambda r: pd.Timestamp(r["signal_time"]))


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 100) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    start, split, end = _scope(frames, scope_days)
    families = _families()
    profile = _profile()
    rows = _family_rows(frames, families, profile)
    selected, ranking = _select(rows, families, split)
    routed = _route(rows, selected)
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown")} for s, f in frames.items()})
    signals = {}
    family_by_name = {f.name: f for f in families}
    for symbol, frame in frames.items():
        signal = pd.Series(False, index=frame.index)
        for regime, family_name in selected[symbol].items():
            if family_name is None:
                continue
            family = family_by_name[family_name]
            signal |= family.signal(frame).fillna(False).astype(bool) & _regime_mask(frame, regime)
        signals[symbol] = signal.astype(bool)
    contract = evaluate_experiment(frames, signals, ExperimentSpec(experiment_id="short_70k_symbol_regime_router_contract", candidate_id="SHORT_70K_SYMBOL_REGIME_ROUTER_RESEARCH", candidate_version="short_70k_symbol_regime_router_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id="ALL_CONTEXT", symbols=SYMBOLS, execution_profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs))))
    contract["mechanism_research"] = {"family": "symbol_regime_router", "selection": "train_70_percent_one_family_per_symbol_regime", "selected": selected, "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
    return {
        "schema_version": "short_70k_symbol_regime_router_search_v1",
        "report": "SHORT_70K_SYMBOL_REGIME_ROUTER_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))},
        "selection_policy": {"family_set": [f.name for f in families], "regimes": list(REGIMES), "train_fraction": 0.70, "minimum_train_trades_per_choice": 10, "selection_key": "train_net_return_bps", "no_full_sample_selection": True},
        "execution_contract": {"entry": "closed signal N -> next 1h open", "exit": "fixed 48 bars", "base_cost_bps": 20.0, "one_position_per_symbol": True, "no_promotion": True},
        "selected_family_by_symbol_regime": selected,
        "train_rank_by_symbol": ranking,
        "routed": {"full": _stats(routed), "recent_120d": _stats([r for r in routed if pd.Timestamp(r["signal_time"]) >= end - pd.Timedelta(days=120)]), "holdout": _stats([r for r in routed if pd.Timestamp(r["signal_time"]) >= split])},
        "contract_validation": contract,
        "target": {"net_return_bps": 70000.0, "target_is_not_acceptance_gate": True},
        "report_hash": canonical_hash({"selected": selected, "routed": _stats(routed), "contract_status": contract.get("status")}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--save", default="analysis/reports/short_70k_symbol_regime_router_search_1h_730d_20260831.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | selected={report['selected_family_by_symbol_regime']}")
    for key in ("full", "holdout"):
        block = report["routed"][key]
        print(key, block.get("trade_count"), round(float(block.get("net_return_bps") or 0.0), 1), round(float(block.get("pf") or 0.0), 2))
    c = report["contract_validation"]
    print("contract", c.get("status"), c.get("walk_forward", {}).get("status"), c.get("monte_carlo", {}).get("status"))


if __name__ == "__main__":
    main()
