# -*- coding: utf-8 -*-
"""Test whether the low-vol SHORT families survive without regime gating.

The prior router only accepted events while the classifier said
``SIDEWAYS_LOWVOL``.  This pre-registered experiment removes that gate (the
family price/flow mechanism stays unchanged), selects one family per symbol
from the first 70% of the 730-day window, and sends the resulting all-context
stream through the canonical evaluator.  It is research-only evidence.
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
from analysis.strategy_factory.short_70k_union_portfolio_research import _families  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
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


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_short_all_context_router_v1",
        timeframe="1h",
        horizon_bars=HORIZON,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def _rows(frame: pd.DataFrame, symbol: str, family: Any, profile: ExecutionProfile) -> list[dict[str, Any]]:
    # The explicit ALL_CONTEXT policy is the hypothesis under test; no
    # hidden regime mask is applied here.
    signal = family.signal(frame).fillna(False).astype(bool)
    events = non_overlapping_event_index(frame, signal, HORIZON)
    positions = [int(frame.index.get_loc(ts)) for ts in events]
    rows = replay_events(
        frame,
        positions,
        side="SHORT",
        profile=profile,
        exit_spec=ExitSpec("fixed_48", HORIZON),
        timeframe="1h",
    )
    for row in rows:
        row["symbol"] = symbol
        row["family"] = family.name
        row["regime_id"] = "ALL_CONTEXT"
    return rows


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return summarize_rows(rows)


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 20) -> dict[str, Any]:
    frames = _load_frames(
        SYMBOLS,
        "data/historical",
        "data/microstructure",
        "data/futures_context",
        allow_derived_oi=True,
    )
    scope_start, split, scope_end = _scope(frames, scope_days)
    profile = _profile()
    families = _families()
    by_family: dict[str, list[dict[str, Any]]] = {family.name: [] for family in families}
    for family in families:
        for symbol, frame in frames.items():
            by_family[family.name].extend(_rows(frame, symbol, family, profile))
        by_family[family.name].sort(key=lambda row: pd.Timestamp(row["signal_time"]))

    selected: dict[str, str] = {}
    ranking: dict[str, list[dict[str, Any]]] = {}
    for symbol in SYMBOLS:
        ranked = []
        for family_name, rows in by_family.items():
            own = [row for row in rows if row["symbol"] == symbol and pd.Timestamp(row["signal_time"]) <= scope_end and pd.Timestamp(row["signal_time"]) >= scope_start]
            train = [row for row in own if pd.Timestamp(row["signal_time"]) < split]
            ranked.append({"family": family_name, "train": _stats(train), "full": _stats(own)})
        eligible = [row for row in ranked if int(row["train"].get("trade_count") or 0) >= 20]
        winner = max(eligible or ranked, key=lambda row: float(row["train"].get("net_return_bps") or -1e18))
        selected[symbol] = str(winner["family"])
        ranking[symbol] = sorted(ranked, key=lambda row: float(row["train"].get("net_return_bps") or -1e18), reverse=True)

    signals = {}
    for symbol, frame in frames.items():
        family = next(item for item in families if item.name == selected[symbol])
        signals[symbol] = family.signal(frame).fillna(False).astype(bool)

    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "regime_gate": "removed"} for s, f in frames.items()})
    spec = ExperimentSpec(
        experiment_id="short_70k_all_context_router_contract",
        candidate_id="SHORT_70K_ALL_CONTEXT_ROUTER_RESEARCH",
        candidate_version="short_70k_all_context_router_v1",
        sleeve="regime_short_research",
        side="SHORT",
        timeframe="1h",
        regime_id="ALL_CONTEXT",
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
        "family": "all_context_symbol_family_router",
        "selected_family_by_symbol": selected,
        "selection": "train_70_percent_one_family_per_symbol_without_regime_gate",
        "target_net_return_bps": 70000.0,
        "target_is_not_acceptance_gate": True,
    }
    return {
        "schema_version": "short_70k_all_context_family_router_search_v1",
        "report": "SHORT_70K_ALL_CONTEXT_FAMILY_ROUTER_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "train_end": split.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))},
        "selection_policy": {"family_set": [f.name for f in families], "train_fraction": 0.70, "minimum_train_trades": 20, "selection_key": "train_net_return_bps", "regime_gate": "none"},
        "selected_family_by_symbol": selected,
        "train_rank_by_symbol": ranking,
        "contract_validation": validation,
        "target": {"net_return_bps": 70000.0, "target_is_not_acceptance_gate": True},
        "report_hash": canonical_hash({"selected": selected, "validation": validation, "data_snapshot": data_snapshot}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=20)
    parser.add_argument("--save", default="analysis/reports/short_70k_all_context_family_router_search_1h_730d_20260831.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    full = report["contract_validation"].get("pooled", {}).get("full", {})
    print(f"Saved: {path} | full={full.get('trade_count')} {round(float(full.get('net_return_bps') or 0.0), 1)} status={report['contract_validation'].get('status')} selected={report['selected_family_by_symbol']}")


if __name__ == "__main__":
    main()
