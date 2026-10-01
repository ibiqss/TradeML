# -*- coding: utf-8 -*-
"""Train-only historical order-book filter on the frozen SHORT router.

The book archive covers the 730-day research window.  This lab joins only
closed-hour depth state, fits one or two book cuts on train events per symbol,
and sends the selected stream through the canonical evaluator.  It is
research-only: no candidate, bundle, or runtime pointer is written.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations, product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report, summarize_rows  # noqa: E402
from analysis.strategy_factory.short_70k_router_feature_filter_search import _base_signal, _scope, _rows  # noqa: E402
from analysis.strategy_factory.short_70k_union_portfolio_research import _families  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
HORIZON = 48
QUANTILES = (0.20, 0.35, 0.50, 0.65, 0.80)
BOOK_FEATURES = (
    "book_imbalance_1_0_last",
    "book_imbalance_1_0_mean",
    "book_imbalance_1_0_p10",
    "book_imbalance_1_0_p90",
    "book_bid_depletion_1_0",
    "book_bid_replenishment_1_0",
    "book_ask_withdrawal_1_0",
    "book_imbalance_2_0_last",
    "book_imbalance_5_0_last",
)


def _join_orderbook(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    root = Path("data/orderbook_context")
    for symbol, frame in frames.items():
        path = root / f"{symbol}USDT_bookdepth_1h.parquet"
        if not path.exists():
            raise FileNotFoundError(path)
        book = pd.read_parquet(path)
        book["timestamp"] = pd.to_datetime(book["timestamp"], utc=True)
        book = book.set_index("timestamp").sort_index()
        available = [x for x in BOOK_FEATURES + ("book_snapshot_count", "book_max_gap_seconds") if x in book.columns]
        value = frame.join(book[available], how="left")
        # The contract names the canonical order-book context column
        # ``depth_imbalance``.  Keep the richer book features for the filter,
        # while exposing this stable alias so the context gate can verify that
        # the required order-book input is actually present.
        if "depth_imbalance" not in value.columns and "book_imbalance_1_0_last" in value.columns:
            value["depth_imbalance"] = value["book_imbalance_1_0_last"]
        # Joining drops attrs; explicitly carry the frozen regime partition and
        # all source identity needed for parity.
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            value.attrs["_contract_regime_table"] = table.copy()
        value.attrs["oi_source"] = frame.attrs.get("oi_source", "unknown")
        value.attrs["orderbook_source"] = str(path)
        value.attrs["symbol"] = symbol
        value.attrs["timeframe"] = frame.attrs.get("timeframe", "1h")
        value["book_imbalance_change6"] = pd.to_numeric(value.get("book_imbalance_1_0_last"), errors="coerce").diff(6)
        value["book_ready"] = value[list(BOOK_FEATURES)].notna().all(axis=1)
        out[symbol] = value
    return out


def _profile() -> ExecutionProfile:
    return ExecutionProfile(profile_id="closed_candle_next_open_short_router_orderbook_filter_v1", timeframe="1h", horizon_bars=HORIZON, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding", "orderbook"))


def _selected(rows: list[dict[str, Any]], spec: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        keep = True
        for idx in (1, 2):
            feature = spec.get(f"feature{idx}")
            if not feature:
                continue
            try: value = float(row.get(f"feature_{feature}"))
            except (TypeError, ValueError): keep = False; break
            if not np.isfinite(value): keep = False; break
            cut = float(spec[f"cut{idx}"])
            keep &= value <= cut if spec[f"direction{idx}"] == "le" else value >= cut
            if not keep: break
        if keep: out.append(row)
    return out


def _score(rows: list[dict[str, Any]], spec: dict[str, Any]) -> dict[str, Any]:
    train = [r for r in _selected(rows, spec) if r["_train"]]
    stats = summarize_rows(train)
    count = int(stats.get("trade_count") or 0)
    return {"trade_count": count, "net_return_bps": stats.get("net_return_bps"), "pf": stats.get("pf"), "avg_bps": float(stats.get("net_return_bps") or 0.0) / max(1, count), "selected_count": len(_selected(rows, spec))}


def _grid(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    values: dict[str, pd.Series] = {}
    for feature in BOOK_FEATURES:
        series = pd.Series([r.get(f"feature_{feature}") for r in rows if r["_train"]], dtype=float).dropna()
        series = series[np.isfinite(series)]
        if len(series) >= 30: values[feature] = series
    candidates: list[dict[str, Any]] = [{"type": "none", "train": _score(rows, {"type": "none"})}]
    for feature, series in values.items():
        for q, direction in product(QUANTILES, ("le", "ge")):
            spec = {"type": "single", "feature1": feature, "direction1": direction, "quantile1": q, "cut1": float(series.quantile(q))}
            spec["train"] = _score(rows, spec)
            if int(spec["train"]["trade_count"]) >= 20: candidates.append(spec)
    # Two book dimensions are an intentionally small, pre-registered pair
    # search (not a full feature-combination mine).
    for f1, f2 in combinations(sorted(values), 2):
        for q1, q2, d1, d2 in product(QUANTILES, QUANTILES, ("le", "ge"), ("le", "ge")):
            spec = {"type": "pair", "feature1": f1, "direction1": d1, "quantile1": q1, "cut1": float(values[f1].quantile(q1)), "feature2": f2, "direction2": d2, "quantile2": q2, "cut2": float(values[f2].quantile(q2))}
            spec["train"] = _score(rows, spec)
            if int(spec["train"]["trade_count"]) >= 20: candidates.append(spec)
    return candidates


def _apply(frame: pd.DataFrame, family: Any, spec: dict[str, Any]) -> pd.Series:
    signal = _base_signal(frame, family)
    for idx in (1, 2):
        feature = spec.get(f"feature{idx}")
        if not feature: continue
        values = pd.to_numeric(frame[feature], errors="coerce")
        cut = float(spec[f"cut{idx}"])
        signal &= values.le(cut) if spec[f"direction{idx}"] == "le" else values.ge(cut)
    return signal.fillna(False).astype(bool)


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50) -> dict[str, Any]:
    frames = _join_orderbook(_load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True))
    scope_start, split, scope_end = _scope(frames, scope_days)
    router_path = Path("analysis/reports/short_70k_symbol_family_router_search_1h_730d_20260831.json")
    router = json.loads(router_path.read_text(encoding="utf-8")); selected_families = router.get("selected_family_by_symbol") or {}
    families = {family.name: family for family in _families()}; profile = _profile()
    selected_filters: dict[str, dict[str, Any]] = {}; rankings: dict[str, list[dict[str, Any]]] = {}
    for symbol in SYMBOLS:
        family = families[str(selected_families[symbol])]
        rows = _rows(frames[symbol], symbol, family, profile)
        for row in rows: row["_train"] = pd.Timestamp(row["signal_time"]) < split
        for row in rows:
            i = int(row["signal_index"])
            for feature in BOOK_FEATURES: row[f"feature_{feature}"] = float(pd.to_numeric(frames[symbol][feature].iloc[i], errors="coerce")) if feature in frames[symbol] and pd.notna(frames[symbol][feature].iloc[i]) else np.nan
        candidates = _grid(rows); winner = max(candidates, key=lambda x: float(x["train"].get("net_return_bps") or -1e18)); selected_filters[symbol] = winner; rankings[symbol] = sorted(candidates, key=lambda x: float(x["train"].get("net_return_bps") or -1e18), reverse=True)[:100]
    signals = {symbol: _apply(frames[symbol], families[str(selected_families[symbol])], selected_filters[symbol]) & (frames[symbol].index >= scope_start) & (frames[symbol].index <= scope_end) for symbol in SYMBOLS}
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat(), "book_source": f.attrs.get("orderbook_source")} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "orderbook_source": f.attrs.get("orderbook_source")} for s, f in frames.items()})
    spec = ExperimentSpec(experiment_id="short_70k_router_orderbook_filter_contract", candidate_id="SHORT_70K_ROUTER_ORDERBOOK_FILTER_RESEARCH", candidate_version="short_70k_router_orderbook_filter_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id="SIDEWAYS_LOWVOL", symbols=SYMBOLS, execution_profile=profile, exit_spec=ExitSpec("fixed_48", HORIZON), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)))
    validation = evaluate_experiment(frames, signals, spec); validation["mechanism_research"] = {"family": "frozen_symbol_family_router_plus_orderbook_filter", "router_artifact": router_path.as_posix(), "selected_family_by_symbol": selected_families, "selected_filter_by_symbol": selected_filters, "selection": "train_only_book_single_or_pair_quantile_minimum_20_events", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
    return {"schema_version": "short_70k_router_orderbook_filter_search_v1", "report": "SHORT_70K_ROUTER_ORDERBOOK_FILTER_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "train_end": split.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))}, "router_selection": {"source_artifact": router_path.as_posix(), "selected_family_by_symbol": selected_families, "selection_not_repeated": True}, "book_feature_set": list(BOOK_FEATURES), "quantiles": list(QUANTILES), "selected_filter_by_symbol": selected_filters, "train_rank_by_symbol": rankings, "context_coverage": {s: int(frames[s]["book_ready"].sum()) for s in SYMBOLS}, "contract_validation": validation, "report_hash": canonical_hash({"selected": selected_filters, "validation": validation, "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=50); parser.add_argument("--save", default="analysis/reports/short_70k_router_orderbook_filter_search_1h_730d_20260831.json"); args = parser.parse_args(); report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs))); path = save_report(report, args.save); full = report["contract_validation"].get("pooled", {}).get("full", {}); print(f"Saved: {path} | full={full.get('trade_count')} net={round(float(full.get('net_return_bps') or 0.0), 1)} status={report['contract_validation'].get('status')}"); print("selected:", json.dumps(report["selected_filter_by_symbol"], default=str))


if __name__ == "__main__": main()
