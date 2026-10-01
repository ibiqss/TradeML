# -*- coding: utf-8 -*-
"""Train-only composite downside-pressure score for the frozen SHORT router.

This is a mechanism test, not an optimizer: the score signs and feature set
are fixed before replay.  Each symbol's score is mapped with an empirical CDF
fit on the train events only, then a single train-selected score threshold is
validated under the canonical closed-candle/next-open contract.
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

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
    save_report,
    summarize_rows,
)
from analysis.strategy_factory.short_70k_router_feature_filter_search import (  # noqa: E402
    ROUTER_ARTIFACT,
    SYMBOLS,
    _base_signal,
    _profile,
    _rows,
    _scope,
)
from analysis.strategy_factory.short_70k_union_portfolio_research import _families  # noqa: E402


SCOPE_DAYS = 730
HORIZON = 48
SCORE_QUANTILES = (0.50, 0.60, 0.70, 0.80)

# Fixed causal score families.  Negative signs mean that lower values indicate
# stronger downside pressure; positive signs reward participation/volume.  The
# second score adds OI building as a distinct positioning confirmation.
SCORE_SPECS: dict[str, tuple[tuple[str, float], ...]] = {
    "pressure_core": (
        ("flow_z48", -1.0),
        ("return24", -1.0),
        ("relative_strength_24", -1.0),
        ("range_position48", -1.0),
        ("rvol20", 1.0),
    ),
    "pressure_with_oi": (
        ("flow_z48", -1.0),
        ("return24", -1.0),
        ("relative_strength_24", -1.0),
        ("range_position48", -1.0),
        ("rvol20", 1.0),
        ("oi_pct_6", 1.0),
    ),
    "pressure_with_funding": (
        ("flow_z48", -1.0),
        ("return24", -1.0),
        ("relative_strength_24", -1.0),
        ("range_position48", -1.0),
        ("rvol20", 1.0),
        ("funding_z_48", 1.0),
    ),
}


def _empirical_percentile(value: float, train_values: np.ndarray) -> float:
    if not np.isfinite(value) or train_values.size < 10:
        return float("nan")
    # Mid-rank CDF from train only.  ``searchsorted`` is deterministic and
    # avoids fitting a model to any holdout/future observations.
    return float(np.searchsorted(train_values, value, side="right") / train_values.size)


def _score_series(frame: pd.DataFrame, train_mask: pd.Series, spec: tuple[tuple[str, float], ...]) -> pd.Series:
    parts: list[pd.Series] = []
    for feature, sign in spec:
        values = pd.to_numeric(frame[feature], errors="coerce")
        train_values = values[train_mask.reindex(frame.index).fillna(False)].dropna().to_numpy(dtype=float)
        train_values = train_values[np.isfinite(train_values)]
        if train_values.size < 30:
            return pd.Series(np.nan, index=frame.index, dtype=float)
        train_values.sort()
        percentiles = values.map(lambda value: _empirical_percentile(float(value), train_values))
        parts.append(percentiles * float(sign))
    # Require all components: silently dropping a missing context component
    # would make the score non-comparable across symbols and periods.
    return pd.concat(parts, axis=1).mean(axis=1, skipna=False)


def _score_rows(rows: list[dict[str, Any]], score_by_index: dict[int, float]) -> None:
    for row in rows:
        row["pressure_score"] = score_by_index.get(int(row["signal_index"]), float("nan"))


def _selected(rows: list[dict[str, Any]], threshold: float | None) -> list[dict[str, Any]]:
    if threshold is None:
        return rows
    selected: list[dict[str, Any]] = []
    for row in rows:
        try:
            score = float(row.get("pressure_score"))
        except (TypeError, ValueError):
            continue
        if np.isfinite(score) and score >= threshold:
            selected.append(row)
    return selected


def _train_choice(rows: list[dict[str, Any]], score_name: str) -> dict[str, Any]:
    train = [row for row in rows if row["_train"] and np.isfinite(float(row.get("pressure_score", np.nan)))]
    candidates: list[dict[str, Any]] = [{"threshold_quantile": None, "threshold": None}]
    if len(train) >= 20:
        scores = np.asarray([float(row["pressure_score"]) for row in train], dtype=float)
        for q in SCORE_QUANTILES:
            candidates.append({"threshold_quantile": q, "threshold": float(np.quantile(scores, q))})
    for item in candidates:
        chosen = [row for row in train if item["threshold"] is None or float(row["pressure_score"]) >= float(item["threshold"])]
        stats = summarize_rows(chosen)
        item["train"] = {
            "trade_count": int(stats.get("trade_count") or 0),
            "net_return_bps": stats.get("net_return_bps"),
            "pf": stats.get("pf"),
            "avg_bps": float(stats.get("net_return_bps") or 0.0) / max(1, int(stats.get("trade_count") or 0)),
            "selected_count": len(chosen),
        }
    eligible = [item for item in candidates if int(item["train"]["trade_count"]) >= 20]
    winner = max(eligible or candidates, key=lambda item: float(item["train"].get("net_return_bps") or -1e18))
    return {"score_name": score_name, **winner}


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50) -> dict[str, Any]:
    router = Path(ROUTER_ARTIFACT)
    source = json.loads(router.read_text(encoding="utf-8")) if router.exists() else {}
    selected_families = source.get("selected_family_by_symbol") or {}
    if set(selected_families) != set(SYMBOLS):
        raise RuntimeError(f"missing router selection: {selected_families}")
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_start, split, scope_end = _scope(frames, scope_days)
    families = {family.name: family for family in _families()}
    profile = _profile()
    rows_by_symbol: dict[str, list[dict[str, Any]]] = {}
    choices: dict[str, dict[str, Any]] = {}
    rankings: dict[str, list[dict[str, Any]]] = {}

    for symbol in SYMBOLS:
        frame = frames[symbol]
        family = families[str(selected_families[symbol])]
        rows = _rows(frame, symbol, family, profile)
        train_mask = pd.Series(pd.to_datetime(frame.index) < split, index=frame.index)
        for row in rows:
            row["_train"] = pd.Timestamp(row["signal_time"]) < split
        score_columns: dict[str, pd.Series] = {}
        for score_name, score_spec in SCORE_SPECS.items():
            score_columns[score_name] = _score_series(frame, train_mask, score_spec)
        # Select a score family and threshold only from train events.  Keep the
        # choice per symbol, as the router already does, but do not inspect
        # holdout/full returns during selection.
        candidates: list[dict[str, Any]] = []
        for score_name, scores in score_columns.items():
            score_by_index = {int(i): float(v) for i, v in enumerate(scores.to_numpy()) if np.isfinite(v)}
            _score_rows(rows, score_by_index)
            choice = _train_choice(rows, score_name)
            choice["score_spec"] = list(SCORE_SPECS[score_name])
            candidates.append(choice)
        winner = max(candidates, key=lambda item: float(item["train"].get("net_return_bps") or -1e18))
        choices[symbol] = winner
        rankings[symbol] = sorted(candidates, key=lambda item: float(item["train"].get("net_return_bps") or -1e18), reverse=True)
        # Re-attach the selected score so the final signal can be built.
        selected_scores = score_columns[winner["score_name"]]
        _score_rows(rows, {int(i): float(v) for i, v in enumerate(selected_scores.to_numpy()) if np.isfinite(v)})
        for row in rows:
            row["_train"] = pd.Timestamp(row["signal_time"]) < split
        rows_by_symbol[symbol] = rows

    signals: dict[str, pd.Series] = {}
    for symbol, frame in frames.items():
        family = families[str(selected_families[symbol])]
        signal = _base_signal(frame, family)
        choice = choices[symbol]
        scores = _score_series(frame, pd.Series(pd.to_datetime(frame.index) < split, index=frame.index), tuple(tuple(x) for x in choice["score_spec"]))
        if choice.get("threshold") is not None:
            signal &= scores.ge(float(choice["threshold"]))
        signals[symbol] = signal.fillna(False).astype(bool)

    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "score": "train_ecdf_pressure_v1"} for s, f in frames.items()})
    spec = ExperimentSpec(
        experiment_id="short_70k_router_pressure_score_contract",
        candidate_id="SHORT_70K_ROUTER_PRESSURE_SCORE_RESEARCH",
        candidate_version="short_70k_router_pressure_score_v1",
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
        "family": "frozen_symbol_family_router_plus_ecdf_pressure_score",
        "router_artifact": router.as_posix(),
        "selected_family_by_symbol": selected_families,
        "selected_score_by_symbol": choices,
        "selection": "train_only_score_family_and_quantile_minimum_20_events",
        "target_net_return_bps": 70000.0,
        "target_is_not_acceptance_gate": True,
    }
    return {
        "schema_version": "short_70k_router_pressure_score_search_v1",
        "report": "SHORT_70K_ROUTER_PRESSURE_SCORE_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "train_end": split.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))},
        "router_selection": {"source_artifact": router.as_posix(), "selected_family_by_symbol": selected_families, "selection_not_repeated": True},
        "score_specs": {name: list(spec) for name, spec in SCORE_SPECS.items()},
        "score_quantiles": list(SCORE_QUANTILES),
        "selected_score_by_symbol": choices,
        "train_rank_by_symbol": rankings,
        "contract_validation": validation,
        "report_hash": canonical_hash({"selected": choices, "validation": validation, "data_snapshot": data_snapshot}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=50)
    parser.add_argument("--save", default="analysis/reports/short_70k_router_pressure_score_search_1h_730d_20260831.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    full = report["contract_validation"].get("pooled", {}).get("full", {})
    print(f"Saved: {path} | full={full.get('trade_count')} net={round(float(full.get('net_return_bps') or 0.0), 1)} status={report['contract_validation'].get('status')}")
    print("selected:", json.dumps(report["selected_score_by_symbol"], default=str))


if __name__ == "__main__":
    main()
