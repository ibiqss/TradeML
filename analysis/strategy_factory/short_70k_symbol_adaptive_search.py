# -*- coding: utf-8 -*-
"""Pre-registered per-symbol adaptation test for the SHORT downside family.

The same small hypothesis set is evaluated on a 70/30 time split.  One
hypothesis is selected per coin using train data only, then the resulting
portfolio is sent through the contract-native evaluator.  This is a research
experiment, never a promotion or runtime write.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, replay_events, save_report, summarize_rows  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "SIDEWAYS_LOWVOL"
SCOPE_DAYS = 730
HORIZON = 48
BASE_COST_BPS = 20.0


@dataclass(frozen=True)
class Variant:
    name: str
    description: str
    signal: Callable[[pd.DataFrame], pd.Series]


def _regime(frame: pd.DataFrame) -> pd.Series:
    table = frame.attrs.get("_contract_regime_table")
    if not isinstance(table, pd.DataFrame):
        return pd.Series(False, index=frame.index)
    return table["regime_id"].reindex(frame.index).eq(REGIME).fillna(False)


def _base(f: pd.DataFrame) -> pd.Series:
    return (
        _regime(f)
        & (f["range_position48"] <= 0.40)
        & (f["return24"] <= 0.00)
        & (f["close"] < f["ema24"])
        & (f["flow_delta"] <= -0.05)
        & (f["rvol20"] >= 1.20)
        & (f["compression_ratio96"] <= 1.00)
        & (f["efficiency_96"] >= 0.08)
        & (f["shock_ratio"] >= 1.00)
        & (f["atr_rank_240"] <= 0.65)
        & (f["peer_basket_return_24"] <= 0.0)
    )


def _variants() -> tuple[Variant, ...]:
    # These were frozen before reading this run's PnL.  They vary one causal
    # dimension at a time around the observed core; no arbitrary coin-specific
    # threshold is introduced.
    return (
        Variant("impulse_e08", "Current efficient downside impulse core.", _base),
        Variant("impulse_e08_flow07", "Require stronger negative flow.", lambda f: _base(f) & (f["flow_delta"] <= -0.07)),
        Variant("impulse_e08_rvol15", "Require high participation.", lambda f: _base(f) & (f["rvol20"] >= 1.50)),
        Variant("impulse_e08_position30", "Require deeper lower-half location.", lambda f: _base(f) & (f["range_position48"] <= 0.30)),
        Variant("persistence_breadth0", "Remove impulse efficiency/shock gates but retain persistence and weak peers.", lambda f: _regime(f) & (f["range_position48"] <= 0.40) & (f["return24"] <= 0.0) & (f["close"] < f["ema24"]) & (f["flow_delta"] <= -0.05) & (f["rvol20"] >= 1.20) & (f["compression_ratio96"] <= 1.00) & (f["peer_basket_return_24"] <= 0.0)),
        Variant("persistence_ema96", "Persistence below the slow EMA.", lambda f: _variants_base_persistence(f) & (f["close"] < f["ema96"])),
        Variant("impulse_e08_breadth_relaxed", "Core with a non-positive rather than strictly weak peer basket.", lambda f: _base(f) & (f["peer_basket_return_24"] <= 0.01)),
        Variant("impulse_e12", "Core with higher 96h efficiency.", lambda f: _base(f) & (f["efficiency_96"] >= 0.12)),
    )


def _variants_base_persistence(f: pd.DataFrame) -> pd.Series:
    return _regime(f) & (f["range_position48"] <= 0.40) & (f["return24"] <= 0.0) & (f["close"] < f["ema24"]) & (f["flow_delta"] <= -0.05) & (f["rvol20"] >= 1.20) & (f["compression_ratio96"] <= 1.00) & (f["peer_basket_return_24"] <= 0.0)


def _events(frame: pd.DataFrame, signal: pd.Series) -> list[int]:
    selected = non_overlapping_event_index(frame, signal.fillna(False).astype(bool), HORIZON)
    return [int(frame.index.get_loc(ts)) for ts in selected]


def _rows(frame: pd.DataFrame, symbol: str, signal: pd.Series, profile: ExecutionProfile) -> list[dict[str, Any]]:
    return [{**r, "symbol": symbol} for r in replay_events(frame, _events(frame, signal), side="SHORT", profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), scenario="base", timeframe="1h")]


def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    s = summarize_rows(rows)
    return {"trade_count": int(s.get("trade_count") or 0), "net_return_bps": s.get("net_return_bps"), "pf": s.get("pf"), "max_dd_bps": s.get("max_dd_bps")}


def _profile() -> ExecutionProfile:
    return ExecutionProfile(profile_id="closed_candle_next_open_short_symbol_adaptive_v1", timeframe="1h", horizon_bars=HORIZON, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 100) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(f.index.max() for f in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    split = scope_start + (scope_end - scope_start) * 0.70
    for f in frames.values():
        table = f.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            scoped = table.copy()
            scoped.loc[(scoped.index < scope_start) | (scoped.index > scope_end), "regime_id"] = "OUT_OF_SCOPE"
            f.attrs["_contract_regime_table"] = scoped
    profile = _profile()
    variants = _variants()
    train_rank: dict[str, list[dict[str, Any]]] = {}
    selected: dict[str, str] = {}
    for symbol, frame in frames.items():
        rows_rank: list[dict[str, Any]] = []
        for variant in variants:
            rows = _rows(frame, symbol, variant.signal(frame), profile)
            train = [r for r in rows if pd.Timestamp(r["signal_time"]) < split]
            st = _stats(train)
            row = {"symbol": symbol, "variant": variant.name, "train": st, "full": _stats(rows), "description": variant.description}
            rows_rank.append(row)
        eligible = [r for r in rows_rank if int(r["train"]["trade_count"]) >= 20]
        winner = max(eligible or rows_rank, key=lambda r: float(r["train"]["net_return_bps"] if r["train"]["net_return_bps"] is not None else -1e18))
        selected[symbol] = str(winner["variant"])
        train_rank[symbol] = sorted(rows_rank, key=lambda r: float(r["train"]["net_return_bps"] if r["train"]["net_return_bps"] is not None else -1e18), reverse=True)

    selected_variants = {v.name: v for v in variants}
    signals = {symbol: selected_variants[selected[symbol]].signal(frame).fillna(False).astype(bool) for symbol, frame in frames.items()}
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown")} for s, f in frames.items()})
    spec = ExperimentSpec(experiment_id="short_70k_symbol_adaptive_contract", candidate_id="SHORT_70K_SYMBOL_ADAPTIVE_RESEARCH", candidate_version="short_70k_symbol_adaptive_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=REGIME, symbols=SYMBOLS, execution_profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)))
    result = evaluate_experiment(frames, signals, spec)
    result["mechanism_research"] = {"family": "symbol_adaptive_downside_impulse", "selection": "train_70_percent_one_variant_per_symbol", "selected": selected, "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
    baseline_signals = {s: _base(f).fillna(False).astype(bool) for s, f in frames.items()}
    baseline = evaluate_experiment(frames, baseline_signals, ExperimentSpec(experiment_id="short_70k_symbol_adaptive_baseline", candidate_id="SHORT_70K_SYMBOL_ADAPTIVE_RESEARCH", candidate_version="short_70k_symbol_adaptive_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=REGIME, symbols=SYMBOLS, execution_profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs))))
    baseline["mechanism_research"] = {"family": "impulse_e08_baseline", "selection": "fixed_baseline", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
    return {"schema_version": "short_70k_symbol_adaptive_search_v1", "report": "SHORT_70K_SYMBOL_ADAPTIVE_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "train_end": split.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))}, "variants": [{"name": v.name, "description": v.description} for v in variants], "train_rank": train_rank, "selected": selected, "result": result, "baseline": baseline, "report_hash": canonical_hash({"selected": selected, "result": result, "baseline": baseline})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--save", default="analysis/reports/short_70k_symbol_adaptive_search_1h_730d_20260830.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | selected={report['selected']}")
    for label in ("baseline", "result"):
        r = report[label]
        s = r.get("pooled", {}).get("full", {})
        print(label, s.get("trade_count"), round(float(s.get("net_return_bps") or 0.0), 1), r.get("status"), r.get("hard_failures"))
    for symbol, rows in report["train_rank"].items():
        top = rows[0]
        print("train_top", symbol, top["variant"], top["train"])


if __name__ == "__main__":
    main()
