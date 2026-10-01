# -*- coding: utf-8 -*-
"""Train-only spot/perpetual context union for the SHORT macro router."""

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
from analysis.strategy_factory.short_70k_router_macro_symbol_search import _macro_features  # noqa: E402
from analysis.strategy_factory.short_70k_spot_basis_search import _impulse, _join_spot  # noqa: E402
from analysis.strategy_factory.short_70k_union_portfolio_research import _families  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZON = 48
SCOPE_DAYS = 730


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_short_router_spot_basis_union_v1",
        timeframe="1h",
        horizon_bars=HORIZON,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding", "spot_basis"),
    )


def _rows(frame: pd.DataFrame, signal: pd.Series, symbol: str, profile: ExecutionProfile) -> list[dict[str, Any]]:
    signal = signal.fillna(False).astype(bool)
    positions = [int(frame.index.get_loc(ts)) for ts in non_overlapping_event_index(frame, signal, HORIZON)]
    rows = replay_events(frame, positions, side="SHORT", profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), timeframe="1h")
    for row in rows:
        row.update({"symbol": symbol, "regime_id": "SIDEWAYS_LOWVOL"})
    return rows


def _overlays(frame: pd.DataFrame) -> dict[str, pd.Series]:
    # The base impulse is copied from the existing spot-basis lab.  Only these
    # three declared orthogonal overlays are allowed; no threshold mining.
    return {
        "spot_taker_selling": _impulse(frame) & (frame["spot_taker_buy_ratio"] <= 0.48),
        "basis_premium_rollover": _impulse(frame) & (frame["basis_bps"] >= 5.0) & (frame["basis_change6"] <= -5.0),
        "perp_leads_down": _impulse(frame) & ((frame["futures_return24"] - frame["spot_return24"]) <= -0.0025),
    }


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50) -> dict[str, Any]:
    frames = _join_spot(_load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True))
    scope_start, split, scope_end = _scope(frames, scope_days)
    profile = _profile()
    macro = _macro_features(frames)
    router_doc = json.loads(Path("analysis/reports/short_70k_router_macro_symbol_search_1h_730d_20260831.json").read_text(encoding="utf-8"))
    selected_families = router_doc.get("router_selection", {}).get("selected_family_by_symbol") or {}
    selected_states = router_doc.get("selected_macro_state_by_symbol") or {}
    families = {item.name: item for item in _families()}
    choices: dict[str, dict[str, Any]] = {}
    core_signals: dict[str, pd.Series] = {}
    overlay_signals: dict[str, dict[str, pd.Series]] = {}
    for symbol, frame in frames.items():
        core = _base_signal(frame, families[str(selected_families[symbol])]) & macro[str(selected_states[symbol])].reindex(frame.index).fillna(False)
        scope = pd.Series(frame.index.to_numpy(), index=frame.index).between(scope_start, scope_end)
        core = core & scope
        core_signals[symbol] = core.fillna(False).astype(bool)
        overlays = {name: value & scope & frame.attrs["_contract_regime_table"]["regime_id"].eq("SIDEWAYS_LOWVOL") for name, value in _overlays(frame).items()}
        overlay_signals[symbol] = {name: value.fillna(False).astype(bool) for name, value in overlays.items()}
        core_rows = _rows(frame, core_signals[symbol], symbol, profile)
        ranked = [{"overlay": "none", "train": summarize_rows([row for row in core_rows if pd.Timestamp(row["signal_time"]) < split]), "full": summarize_rows(core_rows)}]
        for name, overlay in overlay_signals[symbol].items():
            union_rows = _rows(frame, core_signals[symbol] | overlay, symbol, profile)
            train = [row for row in union_rows if pd.Timestamp(row["signal_time"]) < split]
            ranked.append({"overlay": name, "train": summarize_rows(train), "full": summarize_rows(union_rows)})
        eligible = [item for item in ranked if int(item["train"].get("trade_count") or 0) >= 20]
        winner = max(eligible or ranked, key=lambda item: float(item["train"].get("net_return_bps") or -1e18))
        choices[symbol] = {
            "selected_overlay": winner["overlay"],
            "rank": sorted(ranked, key=lambda item: float(item["train"].get("net_return_bps") or -1e18), reverse=True),
            "core_family": selected_families[symbol],
            "macro_state": selected_states[symbol],
        }
    signals = {
        symbol: core_signals[symbol] if choices[symbol]["selected_overlay"] == "none" else core_signals[symbol] | overlay_signals[symbol][choices[symbol]["selected_overlay"]]
        for symbol in SYMBOLS
    }
    data_snapshot = canonical_hash({symbol: {"rows": len(frame), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat(), "spot_source": frame.attrs.get("spot_source")} for symbol, frame in frames.items()})
    context_snapshot = canonical_hash({symbol: {"oi_source": frame.attrs.get("oi_source", "unknown"), "spot_source": frame.attrs.get("spot_source")} for symbol, frame in frames.items()})
    spec = ExperimentSpec(experiment_id="short_70k_router_spot_basis_union_contract", candidate_id="SHORT_70K_ROUTER_SPOT_BASIS_UNION_RESEARCH", candidate_version="short_70k_router_spot_basis_union_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id="SIDEWAYS_LOWVOL", symbols=SYMBOLS, execution_profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)))
    validation = evaluate_experiment(frames, signals, spec)
    validation["mechanism_research"] = {"family": "frozen_macro_router_plus_spot_basis_union", "decisions": choices, "selection": "train_only_per_symbol_overlay_add_if_train_net_improves_minimum_20_events", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
    return {"schema_version": "short_70k_router_spot_basis_union_search_v1", "report": "SHORT_70K_ROUTER_SPOT_BASIS_UNION_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "train_end": split.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))}, "overlay_set": ["spot_taker_selling", "basis_premium_rollover", "perp_leads_down"], "decisions": choices, "contract_validation": validation, "report_hash": canonical_hash({"choices": choices, "validation": validation, "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=50)
    parser.add_argument("--save", default="analysis/reports/short_70k_router_spot_basis_union_search_1h_730d_20260831.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    full = report["contract_validation"].get("pooled", {}).get("full", {})
    print(f"Saved: {path} | full={full.get('trade_count')} net={round(float(full.get('net_return_bps') or 0.0), 1)} status={report['contract_validation'].get('status')}")
    print("decisions:", json.dumps({s: {"selected_overlay": d["selected_overlay"]} for s, d in report["decisions"].items()}))


if __name__ == "__main__":
    main()
