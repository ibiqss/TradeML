# -*- coding: utf-8 -*-
"""Train-only SHORT family+horizon router (research-only).

The family pool and horizon grid are frozen before replay.  A single
family/horizon pair is selected per symbol from the first 70% of the scope;
the selected pair is then replayed on the full window and untouched holdout.
Contract validation is run separately per symbol because a shared execution
profile cannot honestly represent different exit horizons.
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
HORIZONS = (24, 48, 72, 96, 120, 144)
SCOPE_DAYS = 730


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


def _events(frame: pd.DataFrame, family: Any, horizon: int) -> list[int]:
    signal = family.signal(frame).fillna(False).astype(bool) & _regime_mask(frame, family.regime)
    selected = non_overlapping_event_index(frame, signal, horizon)
    return [int(frame.index.get_loc(ts)) for ts in selected]


def _profile(horizon: int, symbol: str | None = None) -> ExecutionProfile:
    suffix = f"_{symbol}" if symbol else ""
    return ExecutionProfile(profile_id=f"closed_candle_next_open_short_family_horizon_router_v1{suffix}", timeframe="1h", horizon_bars=horizon, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def _rows_for(frame: pd.DataFrame, symbol: str, family: Any, horizon: int, profile: ExecutionProfile) -> list[dict[str, Any]]:
    rows = replay_events(frame, _events(frame, family, horizon), side="SHORT", profile=profile, exit_spec=ExitSpec(f"fixed_{horizon}", horizon), timeframe="1h")
    for row in rows:
        row["symbol"] = symbol
        row["family"] = family.name
        row["regime_id"] = family.regime
        row["horizon_bars"] = horizon
    return rows


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return summarize_rows(rows)


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 100) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    start, split, end = _scope(frames, scope_days)
    families = _families()
    pairs = [(family, horizon) for family in families for horizon in HORIZONS]
    pair_rows: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for family, horizon in pairs:
        profile = _profile(horizon)
        rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            rows.extend(_rows_for(frame, symbol, family, horizon, profile))
        pair_rows[(family.name, horizon)] = sorted(rows, key=lambda r: pd.Timestamp(r["signal_time"]))

    selected: dict[str, dict[str, Any]] = {}
    ranking: dict[str, list[dict[str, Any]]] = {}
    for symbol in SYMBOLS:
        ranked: list[dict[str, Any]] = []
        for family, horizon in pairs:
            own = [r for r in pair_rows[(family.name, horizon)] if r["symbol"] == symbol]
            train = [r for r in own if pd.Timestamp(r["signal_time"]) < split]
            ranked.append({"family": family.name, "horizon_bars": horizon, "train": _stats(train), "full": _stats(own), "train_rows": len(train)})
        eligible = [r for r in ranked if int(r["train"].get("trade_count") or 0) >= 20]
        winner = max(eligible or ranked, key=lambda r: float(r["train"].get("net_return_bps") or -1e18))
        selected[symbol] = {"family": winner["family"], "horizon_bars": int(winner["horizon_bars"])}
        ranking[symbol] = sorted(ranked, key=lambda r: float(r["train"].get("net_return_bps") or -1e18), reverse=True)

    routed: list[dict[str, Any]] = []
    for symbol, choice in selected.items():
        routed.extend(r for r in pair_rows[(choice["family"], choice["horizon_bars"])] if r["symbol"] == symbol)
    routed.sort(key=lambda r: pd.Timestamp(r["signal_time"]))
    holdout = [r for r in routed if pd.Timestamp(r["signal_time"]) >= split]
    recent = [r for r in routed if pd.Timestamp(r["signal_time"]) >= end - pd.Timedelta(days=120)]

    # Validate each symbol under its own exact horizon/profile.  This avoids
    # pretending that a mixed-horizon stream has one common exit contract.
    contract_by_symbol: dict[str, dict[str, Any]] = {}
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown")} for s, f in frames.items()})
    family_by_name = {f.name: f for f in families}
    for symbol, choice in selected.items():
        family = family_by_name[choice["family"]]
        horizon = int(choice["horizon_bars"])
        profile = _profile(horizon, symbol)
        signal = family.signal(frames[symbol]).fillna(False).astype(bool)
        spec = ExperimentSpec(experiment_id=f"short_70k_symbol_family_horizon_router_{symbol}", candidate_id="SHORT_70K_SYMBOL_FAMILY_HORIZON_ROUTER_RESEARCH", candidate_version="short_70k_symbol_family_horizon_router_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=family.regime, symbols=(symbol,), execution_profile=profile, exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)))
        result = evaluate_experiment({symbol: frames[symbol]}, {symbol: signal}, spec)
        result["mechanism_research"] = {"family": "symbol_family_horizon_router", "symbol": symbol, "selected": choice, "selection": "train_70_percent_family_and_horizon", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
        contract_by_symbol[symbol] = result

    return {
        "schema_version": "short_70k_symbol_family_horizon_router_search_v1",
        "report": "SHORT_70K_SYMBOL_FAMILY_HORIZON_ROUTER_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))},
        "selection_policy": {"family_set": [f.name for f in families], "horizon_grid": list(HORIZONS), "train_fraction": 0.70, "minimum_train_trades": 20, "selection_key": "train_net_return_bps", "no_full_sample_selection": True},
        "execution_contract": {"entry": "closed signal N -> next 1h open", "exit": "selected fixed horizon per symbol", "base_cost_bps": 20.0, "one_position_per_symbol": True, "mixed_horizon_contract": "validated per symbol", "no_promotion": True},
        "selected_family_horizon_by_symbol": selected,
        "train_rank_by_symbol": ranking,
        "routed": {"full": _stats(routed), "recent_120d": _stats(recent), "holdout": _stats(holdout)},
        "contract_validation_by_symbol": contract_by_symbol,
        "target": {"net_return_bps": 70000.0, "target_is_not_acceptance_gate": True},
        "report_hash": canonical_hash({"selected": selected, "routed": _stats(routed), "contract_status": {s: r.get("status") for s, r in contract_by_symbol.items()}}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--save", default="analysis/reports/short_70k_symbol_family_horizon_router_search_1h_730d_20260831.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | selected={report['selected_family_horizon_by_symbol']}")
    for key in ("full", "holdout"):
        block = report["routed"][key]
        print(key, block.get("trade_count"), round(float(block.get("net_return_bps") or 0.0), 1), round(float(block.get("pf") or 0.0), 2))
    for symbol, result in report["contract_validation_by_symbol"].items():
        full = result.get("pooled", {}).get("full", {})
        print("contract", symbol, result.get("status"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("walk_forward", {}).get("status"), result.get("monte_carlo", {}).get("status"))


if __name__ == "__main__":
    main()
