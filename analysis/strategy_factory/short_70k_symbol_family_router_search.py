# -*- coding: utf-8 -*-
"""Train-only symbol/family router for the 1H SHORT research pool.

The candidate family set is fixed before replay.  One family is selected per
symbol on the first 70% of the 730-day window, then the selected event stream
is evaluated on the full window and the untouched 30% holdout.  This tests a
real portfolio question (different coins can have different short mechanics)
without choosing a family from full-sample PnL.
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


def _events(frame: pd.DataFrame, family: Any) -> list[int]:
    signal = family.signal(frame).fillna(False).astype(bool) & _regime_mask(frame, family.regime)
    selected = non_overlapping_event_index(frame, signal, HORIZON)
    return [int(frame.index.get_loc(ts)) for ts in selected]


def _replay_family(frame: pd.DataFrame, symbol: str, family: Any, profile: ExecutionProfile) -> list[dict[str, Any]]:
    rows = replay_events(frame, _events(frame, family), side="SHORT", profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), timeframe="1h")
    for row in rows:
        row["symbol"] = symbol
        row["family"] = family.name
        row["regime_id"] = family.regime
    return rows


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return summarize_rows(rows)


def _profile() -> ExecutionProfile:
    return ExecutionProfile(profile_id="closed_candle_next_open_short_symbol_family_router_v1", timeframe="1h", horizon_bars=HORIZON, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def _select_family(rows_by_family: dict[str, list[dict[str, Any]]], symbol: str, split: pd.Timestamp) -> tuple[str, list[dict[str, Any]]]:
    ranked = []
    for name, rows in rows_by_family.items():
        own = [r for r in rows if r["symbol"] == symbol]
        train = [r for r in own if pd.Timestamp(r["signal_time"]) < split]
        stats = _stats(train)
        ranked.append({"family": name, "train": stats, "full": _stats(own), "train_rows": len(train)})
    eligible = [r for r in ranked if int(r["train"].get("trade_count") or 0) >= 20]
    winner = max(eligible or ranked, key=lambda r: float(r["train"].get("net_return_bps") or -1e18))
    return str(winner["family"]), sorted(ranked, key=lambda r: float(r["train"].get("net_return_bps") or -1e18), reverse=True)


def _union_selected(rows_by_family: dict[str, list[dict[str, Any]]], selected: dict[str, str]) -> list[dict[str, Any]]:
    rows = []
    for symbol, family in selected.items():
        rows.extend(r for r in rows_by_family[family] if r["symbol"] == symbol)
    return sorted(rows, key=lambda r: pd.Timestamp(r["signal_time"]))


def run(*, scope_days: int = SCOPE_DAYS) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    start, split, end = _scope(frames, scope_days)
    profile = _profile()
    families = _families()
    rows_by_family: dict[str, list[dict[str, Any]]] = {family.name: [] for family in families}
    for family in families:
        for symbol, frame in frames.items():
            rows_by_family[family.name].extend(_replay_family(frame, symbol, family, profile))
        rows_by_family[family.name].sort(key=lambda r: pd.Timestamp(r["signal_time"]))
    selected: dict[str, str] = {}
    ranking: dict[str, list[dict[str, Any]]] = {}
    for symbol in SYMBOLS:
        selected[symbol], ranking[symbol] = _select_family(rows_by_family, symbol, split)
    routed = _union_selected(rows_by_family, selected)
    baseline_family = "lowvol_impulse_e08"
    baseline = [r for r in rows_by_family[baseline_family]]
    holdout_days = max(1, int(round(scope_days * 0.30)))
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown")} for s, f in frames.items()})
    routed_signals = {symbol: next(f.signal(frame) for f in families if f.name == selected[symbol]).fillna(False).astype(bool) for symbol, frame in frames.items()}
    # All selected families belong to SIDEWAYS_LOWVOL, so the canonical
    # evaluator can validate the routed stream without relaxing the regime
    # contract.  Selection itself remains train-only as documented above.
    routed_contract = evaluate_experiment(
        frames,
        routed_signals,
        ExperimentSpec(
            experiment_id="short_70k_symbol_family_router_contract",
            candidate_id="SHORT_70K_SYMBOL_FAMILY_ROUTER_RESEARCH",
            candidate_version="short_70k_symbol_family_router_v1",
            sleeve="regime_short_research",
            side="SHORT",
            timeframe="1h",
            regime_id="SIDEWAYS_LOWVOL",
            symbols=SYMBOLS,
            execution_profile=profile,
            exit_spec=ExitSpec("fixed_48", HORIZON),
            data_snapshot_id=data_snapshot,
            context_snapshot_id=context_snapshot,
            holdout_days=holdout_days,
            random_runs=100,
        ),
    )
    routed_contract["mechanism_research"] = {
        "family": "symbol_family_router",
        "selection": "train_70_percent_one_family_per_symbol",
        "selected": selected,
        "target_net_return_bps": 70000.0,
        "target_is_not_acceptance_gate": True,
    }
    return {
        "schema_version": "short_70k_symbol_family_router_search_v1",
        "report": "SHORT_70K_SYMBOL_FAMILY_ROUTER_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "holdout_days": holdout_days},
        "selection_policy": {"family_set": [f.name for f in families], "train_fraction": 0.70, "minimum_train_trades": 20, "selection_key": "train_net_return_bps", "no_full_sample_selection": True},
        "execution_contract": {"entry": "closed signal N -> next 1h open", "exit": "fixed 48 bars", "base_cost_bps": 20.0, "one_position_per_symbol": True, "no_promotion": True},
        "family_coverage": {name: {"trade_count": len(rows), "symbols": sorted({str(r["symbol"]) for r in rows})} for name, rows in rows_by_family.items()},
        "selected_family_by_symbol": selected,
        "train_rank_by_symbol": ranking,
        "routed": {"full": _stats(routed), "recent_120d": _stats([r for r in routed if pd.Timestamp(r["signal_time"]) >= end - pd.Timedelta(days=120)]), "holdout": _stats([r for r in routed if pd.Timestamp(r["signal_time"]) >= split])},
        "baseline": {"family": baseline_family, "full": _stats(baseline), "recent_120d": _stats([r for r in baseline if pd.Timestamp(r["signal_time"]) >= end - pd.Timedelta(days=120)]), "holdout": _stats([r for r in baseline if pd.Timestamp(r["signal_time"]) >= split])},
        "contract_validation": routed_contract,
        "target": {"net_return_bps": 70000.0, "target_is_not_acceptance_gate": True},
        "report_hash": canonical_hash({"selected": selected, "routed": _stats(routed), "baseline": _stats(baseline)}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--save", default="analysis/reports/short_70k_symbol_family_router_search_1h_730d_20260831.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | selected={report['selected_family_by_symbol']}")
    for key in ("baseline", "routed"):
        full = report[key]["full"]
        hold = report[key]["holdout"]
        print(key, full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), round(float(full.get("pf") or 0.0), 2), round(float(hold.get("net_return_bps") or 0.0), 1))


if __name__ == "__main__":
    main()
