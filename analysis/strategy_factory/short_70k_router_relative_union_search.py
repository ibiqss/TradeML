# -*- coding: utf-8 -*-
"""Train-only union of the best SHORT router and a relative-strength fade.

The macro router is the current exploratory ceiling.  This lab asks one
bounded question: can a declared, orthogonal leader-fade stream add value to
it without changing the core family selection?  The add/no-add decision is
made on the first 70% only and the union is then sent through the canonical
contract evaluator.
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
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
    replay_events,
    save_report,
    summarize_rows,
)
from analysis.strategy_factory.short_70k_router_feature_filter_search import _base_signal, _scope  # noqa: E402
from analysis.strategy_factory.short_70k_router_macro_symbol_search import _macro_features  # noqa: E402
from analysis.strategy_factory.short_70k_union_portfolio_research import _families  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZON = 48
SCOPE_DAYS = 730


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_short_router_relative_union_v1",
        timeframe="1h",
        horizon_bars=HORIZON,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def _relative_fade(frame: pd.DataFrame) -> pd.Series:
    """Declared leader-fade stream; all inputs are closed-candle features."""

    return (
        (frame["relative_strength_24"] >= 0.003)
        & (frame["relative_strength_24"] < frame["relative_strength_24"].shift(1))
        & (frame["peer_basket_return_24"] < 0.0)
        & (frame["close"] < frame["ema12"])
        & (frame["flow_delta"] <= 0.0)
    )


def _rows(frame: pd.DataFrame, signal: pd.Series, symbol: str, profile: ExecutionProfile) -> list[dict[str, Any]]:
    signal = signal.fillna(False).astype(bool)
    positions = [int(frame.index.get_loc(ts)) for ts in non_overlapping_event_index(frame, signal, HORIZON)]
    rows = replay_events(
        frame,
        positions,
        side="SHORT",
        profile=profile,
        exit_spec=ExitSpec("fixed_48", HORIZON),
        timeframe="1h",
    )
    for row in rows:
        row.update({"symbol": symbol, "regime_id": "SIDEWAYS_LOWVOL"})
    return rows


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_start, split, scope_end = _scope(frames, scope_days)
    profile = _profile()
    router_doc = json.loads(Path("analysis/reports/short_70k_router_macro_symbol_search_1h_730d_20260831.json").read_text(encoding="utf-8"))
    selected_families = router_doc.get("router_selection", {}).get("selected_family_by_symbol") or {}
    selected_states = router_doc.get("selected_macro_state_by_symbol") or {}
    families = {item.name: item for item in _families()}
    macro = _macro_features(frames)
    core_by_symbol: dict[str, pd.Series] = {}
    extra_by_symbol: dict[str, pd.Series] = {}
    decisions: dict[str, dict[str, Any]] = {}
    for symbol, frame in frames.items():
        family = families[str(selected_families[symbol])]
        state = macro[str(selected_states[symbol])].reindex(frame.index).fillna(False)
        core = _base_signal(frame, family) & state
        extra = _relative_fade(frame)
        scope = pd.Series(frame.index.to_numpy(), index=frame.index).between(scope_start, scope_end)
        core &= scope
        extra &= scope & frame.attrs["_contract_regime_table"]["regime_id"].eq("SIDEWAYS_LOWVOL")
        core_by_symbol[symbol] = core.fillna(False).astype(bool)
        extra_by_symbol[symbol] = extra.fillna(False).astype(bool)
        core_rows = _rows(frame, core, symbol, profile)
        union_rows = _rows(frame, core | extra, symbol, profile)
        core_train = [row for row in core_rows if pd.Timestamp(row["signal_time"]) < split]
        union_train = [row for row in union_rows if pd.Timestamp(row["signal_time"]) < split]
        core_stats = summarize_rows(core_train)
        union_stats = summarize_rows(union_train)
        core_count = int(core_stats.get("trade_count") or 0)
        union_count = int(union_stats.get("trade_count") or 0)
        # Add the orthogonal stream only if it has a comparable train sample
        # and a strictly better train net; otherwise keep the frozen core.
        use_union = union_count >= 20 and float(union_stats.get("net_return_bps") or -1e18) > float(core_stats.get("net_return_bps") or -1e18)
        decisions[symbol] = {
            "use_union": bool(use_union),
            "core_train": core_stats,
            "union_train": union_stats,
            "core_signal_count": int(core.sum()),
            "extra_signal_count": int(extra.sum()),
            "selected_family": selected_families[symbol],
            "selected_macro_state": selected_states[symbol],
        }

    signals = {
        symbol: (core_by_symbol[symbol] | extra_by_symbol[symbol]) if decisions[symbol]["use_union"] else core_by_symbol[symbol]
        for symbol in SYMBOLS
    }
    data_snapshot = canonical_hash({symbol: {"rows": len(frame), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()} for symbol, frame in frames.items()})
    context_snapshot = canonical_hash({symbol: {"oi_source": frame.attrs.get("oi_source", "unknown"), "union": "relative_fade"} for symbol, frame in frames.items()})
    spec = ExperimentSpec(
        experiment_id="short_70k_router_relative_union_contract",
        candidate_id="SHORT_70K_ROUTER_RELATIVE_UNION_RESEARCH",
        candidate_version="short_70k_router_relative_union_v1",
        sleeve="regime_short_research",
        side="SHORT",
        timeframe="1h",
        regime_id="SIDEWAYS_LOWVOL",
        symbols=SYMBOLS,
        execution_profile=profile,
        exit_spec=ExitSpec("fixed_48", HORIZON),
        data_snapshot_id=data_snapshot,
        context_snapshot_id=context_snapshot,
        holdout_days=max(1, int(round(scope_days * 0.30))),
        random_runs=max(10, int(random_runs)),
    )
    validation = evaluate_experiment(frames, signals, spec)
    validation["mechanism_research"] = {
        "family": "frozen_macro_router_plus_relative_fade_union",
        "router_artifact": "analysis/reports/short_70k_router_macro_symbol_search_1h_730d_20260831.json",
        "decisions": decisions,
        "selection": "train_only_per_symbol_add_union_if_train_net_improves_and_minimum_20_events",
        "target_net_return_bps": 70000.0,
        "target_is_not_acceptance_gate": True,
    }
    return {
        "schema_version": "short_70k_router_relative_union_search_v1",
        "report": "SHORT_70K_ROUTER_RELATIVE_UNION_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "train_end": split.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))},
        "router_selection": {"source_artifact": "analysis/reports/short_70k_router_macro_symbol_search_1h_730d_20260831.json", "selected_family_by_symbol": selected_families, "selected_macro_state_by_symbol": selected_states},
        "union_overlay": "relative_strength_leader_fade",
        "decisions": decisions,
        "contract_validation": validation,
        "report_hash": canonical_hash({"decisions": decisions, "validation": validation, "data_snapshot": data_snapshot}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=50)
    parser.add_argument("--save", default="analysis/reports/short_70k_router_relative_union_search_1h_730d_20260831.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    full = report["contract_validation"].get("pooled", {}).get("full", {})
    print(f"Saved: {path} | full={full.get('trade_count')} net={round(float(full.get('net_return_bps') or 0.0), 1)} status={report['contract_validation'].get('status')}")
    print("decisions:", json.dumps(report["decisions"], default=str))


if __name__ == "__main__":
    main()
