# -*- coding: utf-8 -*-
"""Research a bounded two-context gate on the frozen SHORT family router.

This is deliberately an exploratory extension of the single-feature router
filter.  The per-symbol family is frozen from the previous router artifact;
only a pair of causal, train-fitted quantile cuts is selected.  The report is
contract-validated but can never promote or replace the router by itself.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
    save_report,
    summarize_rows,
)
from analysis.strategy_factory.short_70k_router_feature_filter_search import (  # noqa: E402
    FEATURES,
    ROUTER_ARTIFACT,
    SYMBOLS,
    _base_signal,
    _profile,
    _rows,
    _scope,
)
from analysis.strategy_factory.short_70k_union_portfolio_research import _families  # noqa: E402


HORIZON = 48
SCOPE_DAYS = 730
QUANTILES = (0.20, 0.35, 0.50, 0.65, 0.80)


def _selected(rows: list[dict[str, Any]], spec: dict[str, Any]) -> list[dict[str, Any]]:
    if spec.get("type") == "none":
        return rows
    selected = []
    for row in rows:
        keep = True
        for idx in (1, 2):
            feature = spec.get(f"feature{idx}")
            if not feature:
                continue
            try:
                value = float(row.get(f"feature_{feature}"))
            except (TypeError, ValueError):
                keep = False
                break
            if not np.isfinite(value):
                keep = False
                break
            cut = float(spec[f"cut{idx}"])
            keep &= value <= cut if spec[f"direction{idx}"] == "le" else value >= cut
            if not keep:
                break
        if keep:
            selected.append(row)
    return selected


def _train_score(rows: list[dict[str, Any]], spec: dict[str, Any]) -> dict[str, Any]:
    train = [row for row in _selected(rows, spec) if row["_train"]]
    stats = summarize_rows(train)
    count = int(stats.get("trade_count") or 0)
    return {
        "trade_count": count,
        "net_return_bps": stats.get("net_return_bps"),
        "pf": stats.get("pf"),
        "avg_bps": float(stats.get("net_return_bps") or 0.0) / max(1, count),
        "selected_count": len(_selected(rows, spec)),
    }


def _candidate_grid(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = [{"type": "none", "train": _train_score(rows, {"type": "none"})}]
    train_values: dict[str, pd.Series] = {}
    for feature in FEATURES:
        values = pd.Series(
            [row.get(f"feature_{feature}") for row in rows if row["_train"]],
            dtype=float,
        ).dropna()
        values = values[np.isfinite(values)]
        if len(values) >= 30:
            train_values[feature] = values

    # Pair candidates are pre-registered as all feature pairs with the same
    # five quantile levels and both directions.  Selection is train-only.
    for feature1, feature2 in combinations(sorted(train_values), 2):
        for quantile1 in QUANTILES:
            cut1 = float(train_values[feature1].quantile(quantile1))
            for quantile2 in QUANTILES:
                cut2 = float(train_values[feature2].quantile(quantile2))
                for direction1 in ("le", "ge"):
                    for direction2 in ("le", "ge"):
                        spec = {
                            "type": "pair",
                            "feature1": feature1,
                            "direction1": direction1,
                            "quantile1": quantile1,
                            "cut1": cut1,
                            "feature2": feature2,
                            "direction2": direction2,
                            "quantile2": quantile2,
                            "cut2": cut2,
                        }
                        spec["train"] = _train_score(rows, spec)
                        # Do not select a tiny train fragment that can only
                        # manufacture a high total from a handful of rows.
                        if int(spec["train"]["trade_count"]) >= 20:
                            candidates.append(spec)
    return candidates


def _apply_signal(frame: pd.DataFrame, family: Any, spec: dict[str, Any]) -> pd.Series:
    signal = _base_signal(frame, family)
    if spec.get("type") == "none":
        return signal.fillna(False).astype(bool)
    for idx in (1, 2):
        values = pd.to_numeric(frame[str(spec[f"feature{idx}"])], errors="coerce")
        if spec[f"direction{idx}"] == "le":
            signal &= values.le(float(spec[f"cut{idx}"]))
        else:
            signal &= values.ge(float(spec[f"cut{idx}"]))
    return signal.fillna(False).astype(bool)


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 20) -> dict[str, Any]:
    router = Path(ROUTER_ARTIFACT)
    source = json.loads(router.read_text(encoding="utf-8")) if router.exists() else {}
    selected_families = source.get("selected_family_by_symbol") or {}
    if set(selected_families) != set(SYMBOLS):
        raise RuntimeError(f"missing router selection: {selected_families}")

    frames = _load_frames(
        SYMBOLS,
        "data/historical",
        "data/microstructure",
        "data/futures_context",
        allow_derived_oi=True,
    )
    scope_start, split, scope_end = _scope(frames, scope_days)
    families = {family.name: family for family in _families()}
    profile = _profile()
    rows_by_symbol: dict[str, list[dict[str, Any]]] = {}
    selected_filters: dict[str, dict[str, Any]] = {}
    rankings: dict[str, list[dict[str, Any]]] = {}

    for symbol in SYMBOLS:
        family = families[str(selected_families[symbol])]
        rows = _rows(frames[symbol], symbol, family, profile)
        for row in rows:
            row["_train"] = pd.Timestamp(row["signal_time"]) < split
        rows_by_symbol[symbol] = rows
        candidates = _candidate_grid(rows)
        winner = max(
            candidates,
            key=lambda item: float(item["train"].get("net_return_bps") or -1e18),
        )
        selected_filters[symbol] = winner
        rankings[symbol] = sorted(
            candidates,
            key=lambda item: float(item["train"].get("net_return_bps") or -1e18),
            reverse=True,
        )[:100]

    signals = {
        symbol: _apply_signal(frames[symbol], families[str(selected_families[symbol])], selected_filters[symbol])
        for symbol in SYMBOLS
    }
    data_snapshot = canonical_hash(
        {s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()}
    )
    context_snapshot = canonical_hash(
        {s: {"oi_source": f.attrs.get("oi_source", "unknown"), "filter": "train_only_pair_quantile_v1"} for s, f in frames.items()}
    )
    spec = ExperimentSpec(
        experiment_id="short_70k_router_pair_filter_contract",
        candidate_id="SHORT_70K_ROUTER_PAIR_FILTER_RESEARCH",
        candidate_version="short_70k_router_pair_filter_v1",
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
        "family": "frozen_symbol_family_router_plus_pair_filter",
        "router_artifact": router.as_posix(),
        "selected_family_by_symbol": selected_families,
        "selected_filter_by_symbol": selected_filters,
        "selection": "train_only_two_feature_quantile_minimum_20_events",
        "target_net_return_bps": 70000.0,
        "target_is_not_acceptance_gate": True,
    }
    return {
        "schema_version": "short_70k_router_pair_filter_search_v1",
        "report": "SHORT_70K_ROUTER_PAIR_FILTER_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {
            "timeframe": "1h",
            "scope_days": int(scope_days),
            "scope_start": scope_start.isoformat(),
            "train_end": split.isoformat(),
            "scope_end": scope_end.isoformat(),
            "holdout_days": max(1, int(round(scope_days * 0.30))),
        },
        "router_selection": {
            "source_artifact": router.as_posix(),
            "selected_family_by_symbol": selected_families,
            "selection_not_repeated": True,
        },
        "feature_set": list(FEATURES),
        "quantiles": list(QUANTILES),
        "selected_filter_by_symbol": selected_filters,
        "train_rank_by_symbol": rankings,
        "contract_validation": validation,
        "report_hash": canonical_hash({"selected": selected_filters, "validation": validation, "data_snapshot": data_snapshot}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=20)
    parser.add_argument("--save", default="analysis/reports/short_70k_router_pair_filter_search_1h_730d_20260831.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    full = report["contract_validation"].get("pooled", {}).get("full", {})
    print(
        f"Saved: {path} | full={full.get('trade_count')} "
        f"{round(float(full.get('net_return_bps') or 0.0), 1)} "
        f"status={report['contract_validation'].get('status')} "
        f"selected={report['selected_filter_by_symbol']}"
    )


if __name__ == "__main__":
    main()
