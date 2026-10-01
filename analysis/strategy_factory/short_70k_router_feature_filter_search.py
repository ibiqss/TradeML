# -*- coding: utf-8 -*-
"""Train-only per-symbol context filter on the frozen SHORT router.

The family choice is imported from the prior symbol-family router artifact and
never re-selected here.  A single quantile cut on one causal feature is fit per
coin from train trades only; the resulting stream is contract-validated.
"""

from __future__ import annotations

import argparse
import json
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
HORIZON = 48
SCOPE_DAYS = 730
QUANTILES = (0.20, 0.35, 0.50, 0.65, 0.80)
FEATURES = ("oi_pct_6", "oi_pct_24", "funding_rate", "funding_z_48", "flow_delta", "flow_z48", "delta_ratio", "delta_ratio_1h", "agg_delta_ratio_1h", "large_delta_ratio_10k", "large_delta_ratio_50k", "taker_buy_ratio", "atr_rank_240", "atr_pct", "z48", "efficiency_96", "return24", "range_position48", "relative_strength_24", "peer_basket_return_24", "rvol20", "compression_ratio96", "shock_ratio", "close_location")
ROUTER_ARTIFACT = "analysis/reports/short_70k_symbol_family_router_search_1h_730d_20260831.json"


def _scope(frames: dict[str, pd.DataFrame], scope_days: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values()); start = end - pd.Timedelta(days=int(scope_days)); split = start + (end - start) * 0.70
    for frame in frames.values():
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            scoped = table.copy(); scoped.loc[(scoped.index < start) | (scoped.index > end), "regime_id"] = "OUT_OF_SCOPE"; frame.attrs["_contract_regime_table"] = scoped
    return start, split, end


def _profile() -> ExecutionProfile:
    return ExecutionProfile(profile_id="closed_candle_next_open_short_router_feature_filter_v1", timeframe="1h", horizon_bars=HORIZON, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def _base_signal(frame: pd.DataFrame, family: Any) -> pd.Series:
    table = frame.attrs.get("_contract_regime_table")
    regime = table["regime_id"].reindex(frame.index).eq(family.regime).fillna(False) if isinstance(table, pd.DataFrame) else pd.Series(False, index=frame.index)
    return (family.signal(frame).fillna(False).astype(bool) & regime)


def _rows(frame: pd.DataFrame, symbol: str, family: Any, profile: ExecutionProfile) -> list[dict[str, Any]]:
    signal = _base_signal(frame, family); events = non_overlapping_event_index(frame, signal, HORIZON); positions = [int(frame.index.get_loc(ts)) for ts in events]
    rows = replay_events(frame, positions, side="SHORT", profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), timeframe="1h")
    for row in rows:
        row["symbol"] = symbol; row["family"] = family.name; row["regime_id"] = family.regime; row["signal_index"] = int(row["signal_index"])
        for feature in FEATURES:
            value = pd.to_numeric(frame[feature].iloc[row["signal_index"]], errors="coerce") if feature in frame else np.nan
            row[f"feature_{feature}"] = float(value) if pd.notna(value) and np.isfinite(float(value)) else np.nan
    return rows


def _score(rows: list[dict[str, Any]], name: str, cut: float | None = None, direction: str | None = None) -> dict[str, Any]:
    if cut is None:
        selected = rows
    else:
        selected = []
        for row in rows:
            try:
                value = float(row.get(f"feature_{name}"))
            except (TypeError, ValueError):
                continue
            if not np.isfinite(value):
                continue
            if (direction == "le" and value <= cut) or (direction != "le" and value >= cut):
                selected.append(row)
    train = [row for row in selected if row["_train"]]; stats = summarize_rows(train)
    return {"trade_count": int(stats.get("trade_count") or 0), "net_return_bps": stats.get("net_return_bps"), "pf": stats.get("pf"), "avg_bps": (float(stats.get("net_return_bps") or 0.0) / max(1, int(stats.get("trade_count") or 0))), "selected_count": len(selected)}


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 20) -> dict[str, Any]:
    artifact = Path(ROUTER_ARTIFACT); source = json.loads(artifact.read_text(encoding="utf-8")) if artifact.exists() else {}; selected_families = source.get("selected_family_by_symbol") or {}
    if set(selected_families) != set(SYMBOLS):
        raise RuntimeError(f"missing router selection: {selected_families}")
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True); scope_start, split, scope_end = _scope(frames, scope_days)
    families = {family.name: family for family in _families()}; profile = _profile(); rows_by_symbol: dict[str, list[dict[str, Any]]] = {}
    for symbol in SYMBOLS:
        rows = _rows(frames[symbol], symbol, families[str(selected_families[symbol])], profile)
        for row in rows: row["_train"] = pd.Timestamp(row["signal_time"]) < split
        rows_by_symbol[symbol] = rows
    selected_filters: dict[str, dict[str, Any]] = {}; rankings: dict[str, list[dict[str, Any]]] = {}
    for symbol, rows in rows_by_symbol.items():
        candidates = [{"type": "none", "feature": None, "direction": None, "quantile": None, "cut": None, "train": _score(rows, "none")}]
        for feature in FEATURES:
            values = pd.Series([row.get(f"feature_{feature}") for row in rows], dtype=float).dropna()
            train_values = pd.Series([row.get(f"feature_{feature}") for row in rows if row["_train"]], dtype=float).dropna()
            if len(train_values) < 30: continue
            for quantile in QUANTILES:
                cut = float(train_values.quantile(quantile))
                for direction in ("le", "ge"):
                    candidates.append({"type": "single", "feature": feature, "direction": direction, "quantile": quantile, "cut": cut, "train": _score(rows, feature, cut, direction)})
        eligible = [item for item in candidates if int(item["train"]["trade_count"]) >= 20]
        winner = max(eligible or candidates, key=lambda item: float(item["train"]["net_return_bps"] or -1e18))
        selected_filters[symbol] = winner; rankings[symbol] = sorted(candidates, key=lambda item: float(item["train"]["net_return_bps"] or -1e18), reverse=True)
    signals: dict[str, pd.Series] = {}
    for symbol, frame in frames.items():
        family = families[str(selected_families[symbol])]; signal = _base_signal(frame, family); filt = selected_filters[symbol]
        if filt["type"] == "single":
            values = pd.to_numeric(frame[str(filt["feature"])], errors="coerce"); signal &= values.le(float(filt["cut"])) if filt["direction"] == "le" else values.ge(float(filt["cut"]))
        signals[symbol] = signal.fillna(False).astype(bool)
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()}); context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "filter": "train_only_single_quantile_v1"} for s, f in frames.items()})
    spec = ExperimentSpec(experiment_id="short_70k_router_feature_filter_contract", candidate_id="SHORT_70K_ROUTER_FEATURE_FILTER_RESEARCH", candidate_version="short_70k_router_feature_filter_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=REGIME, symbols=SYMBOLS, execution_profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)))
    validation = evaluate_experiment(frames, signals, spec); validation["mechanism_research"] = {"family": "frozen_symbol_family_router_plus_filter", "router_artifact": artifact.as_posix(), "selected_family_by_symbol": selected_families, "selected_filter_by_symbol": selected_filters, "selection": "train_only_single_feature_quantile_minimum_20_events", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
    return {"schema_version": "short_70k_router_feature_filter_search_v1", "report": "SHORT_70K_ROUTER_FEATURE_FILTER_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "train_end": split.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))}, "router_selection": {"source_artifact": artifact.as_posix(), "selected_family_by_symbol": selected_families, "selection_not_repeated": True}, "feature_set": list(FEATURES), "quantiles": list(QUANTILES), "selected_filter_by_symbol": selected_filters, "train_rank_by_symbol": rankings, "contract_validation": validation, "report_hash": canonical_hash({"selected": selected_filters, "validation": validation, "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=20); parser.add_argument("--save", default="analysis/reports/short_70k_router_feature_filter_search_1h_730d_20260831.json"); args = parser.parse_args(); report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs))); path = save_report(report, args.save); full = report["contract_validation"].get("pooled", {}).get("full", {}); print(f"Saved: {path} | full={full.get('trade_count')} {round(float(full.get('net_return_bps') or 0.0), 1)} status={report['contract_validation'].get('status')} selected={report['selected_filter_by_symbol']}")


if __name__ == "__main__":
    main()
