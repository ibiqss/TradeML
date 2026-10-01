# -*- coding: utf-8 -*-
"""Causal mechanism router search for the active SHORT regimes.

The router is intentionally small and pre-registered.  It combines a handful
of interpretable SHORT mechanisms, but chooses between them at a signal time
only from outcomes whose exit candle is already closed.  The router
configuration is selected on the declared training segment; the resulting
signals are then replayed unchanged through the canonical evaluator.

This is research-only.  It cannot create candidates, bundles, live configs or
orders.  A high full-sample result is not accepted unless every strict
validation gate passes.
"""

from __future__ import annotations

import argparse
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
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    classify_regimes,
    evaluate_experiment,
    save_report,
)
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _mechanisms, _prep  # noqa: E402
from analysis.strategy_factory.short_70k_ranker_context_gate import _build_signal, _select  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import SYMBOLS, _features, _scope  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


REGIMES = tuple(SHORT_ACTIVE_REGIMES)
HORIZONS = (48, 96)
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0
COST_BPS = 20.0

# The catalog is deliberately small.  The first mechanism is the previously
# robust downside impulse; the others are simple price/flow structures.  The
# causal model is included only as one candidate, never as an oracle.
MECHANISM_NAMES = (
    "downside_impulse",
    "upper_sweep",
    "trend_break",
    "rally_rollover",
    "ranker",
)
ROUTER_CONFIGS = tuple(
    {
        "window_bars": window,
        "min_history": minimum,
        "score": score,
        "fallback": fallback,
    }
    for window in (720, 1440, 2160)
    for minimum in (4, 8, 12)
    # Mean is sufficient for this first bounded screen; keeping a single
    # aggregation avoids spending the research budget on a cosmetic statistic
    # variant that would make the router easier to overfit.
    for score in ("mean",)
    for fallback in ("downside_impulse", "ranker")
)


def _impulse(frame: pd.DataFrame) -> pd.Series:
    """Fixed causal downside impulse used by the earlier robust study."""
    return (
        (frame["range_position48"] <= 0.40)
        & (frame["return24"] <= 0.00)
        & (frame["close"] < frame["ema24"])
        & (frame["flow_delta"] <= -0.05)
        & (frame["rvol20"] >= 1.20)
        & (frame["compression_ratio96"] <= 1.00)
        & (frame["efficiency_96"] >= 0.08)
        & (frame["shock_ratio"] >= 1.00)
        & (frame["atr_rank_240"] <= 0.65)
        & (frame["peer_basket_return_24"] <= 0.0)
    ).fillna(False).astype(bool)


def _mechanism_signals(frame: pd.DataFrame, regime_mask: pd.Series) -> dict[str, pd.Series]:
    fixed = {mechanism.name: mechanism.fn(frame) for mechanism in _mechanisms()}
    # The mechanism expansion names are stable and use shifted rolling levels.
    # Any missing feature is treated as false rather than silently imputed.
    wanted = {
        "upper_sweep": fixed.get("upper_sweep"),
        "trend_break": fixed.get("trend_break"),
        "rally_rollover": fixed.get("rally_rollover"),
    }
    out: dict[str, pd.Series] = {"downside_impulse": _impulse(frame)}
    for name, signal in wanted.items():
        out[name] = (signal if signal is not None else pd.Series(False, index=frame.index)).fillna(False).astype(bool)
    # Regime membership is part of every candidate mechanism, including the
    # model score.  It is evaluated at the closed signal candle.
    return {name: (signal & regime_mask).fillna(False).astype(bool) for name, signal in out.items()}


def _event_value(frame: pd.DataFrame, timestamp: pd.Timestamp, horizon: int) -> float | None:
    position = int(frame.index.get_loc(timestamp))
    if position + int(horizon) >= len(frame):
        return None
    entry = float(frame["open"].iloc[position + 1])
    exit_price = float(frame["close"].iloc[position + int(horizon)])
    if not np.isfinite(entry) or entry <= 0.0 or not np.isfinite(exit_price):
        return None
    return float((entry - exit_price) / entry * 10_000.0 - COST_BPS)


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= start) & (frame.index < end)
    positions = np.flatnonzero(mask.to_numpy())
    last = len(frame) - int(horizon) - 1
    valid = [int(position) for position in positions if int(position) <= last]
    marker = pd.Series(False, index=frame.index)
    if not valid:
        return []
    marker.iloc[valid] = True
    return list(non_overlapping_event_index(frame, marker, int(horizon)))


def _stats(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"trades": 0, "net_bps": 0.0, "pf": None, "avg_bps": None}
    positive = float(array[array > 0].sum())
    negative = float(-array[array < 0].sum())
    return {
        "trades": int(len(array)),
        "net_bps": float(array.sum()),
        "pf": float(positive / negative) if negative else None,
        "avg_bps": float(array.mean()),
    }


def _causal_router(
    frame: pd.DataFrame,
    candidates: dict[str, pd.Series],
    *,
    horizon: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
    config: dict[str, Any],
) -> tuple[pd.Series, dict[str, Any]]:
    """Route signals with a strictly past-completed-outcome score.

    At candle ``t`` an event ending at ``e + horizon`` is available only when
    ``e + horizon <= t``.  This is the key anti-look-ahead rule.  Candidate
    event streams are non-overlapping within each mechanism; the final router
    stream is replayed through the canonical non-overlap guard as well.
    """
    horizon = int(horizon)
    window = int(config["window_bars"])
    minimum = int(config["min_history"])
    fallback = str(config["fallback"])
    score_mode = str(config["score"])
    positions = {timestamp: index for index, timestamp in enumerate(frame.index)}
    event_map: dict[str, list[tuple[int, float]]] = {}
    for name, signal in candidates.items():
        stream: list[tuple[int, float]] = []
        for timestamp in _events(frame, signal, horizon, start, end):
            value = _event_value(frame, timestamp, horizon)
            if value is None:
                continue
            stream.append((positions[timestamp], value))
        event_map[name] = stream

    # Turn completed-event histories into prefix arrays.  A naive
    # implementation scans every historical event for every candle and makes
    # the bounded grid needlessly quadratic.  The prefix arrays preserve the
    # same information while making each router configuration linear.
    n_rows = len(frame)
    history_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name, stream in event_map.items():
        available = np.zeros(n_rows, dtype=float)
        present = np.zeros(n_rows, dtype=float)
        for event_index, value in stream:
            available_at = int(event_index) + horizon
            if 0 <= available_at < n_rows:
                available[available_at] = float(value)
                present[available_at] = 1.0
        history_arrays[name] = (np.concatenate(([0.0], np.cumsum(available))), np.concatenate(([0.0], np.cumsum(present))), available)

    candidate_arrays = {name: signal.to_numpy(dtype=bool, na_value=False) for name, signal in candidates.items()}
    selected = pd.Series(False, index=frame.index)
    route_counts: dict[str, int] = {name: 0 for name in candidates}
    route_trace: list[dict[str, Any]] = []
    for current_index, timestamp in enumerate(frame.index):
        if timestamp < start or timestamp >= end:
            continue
        active = [name for name, values in candidate_arrays.items() if bool(values[current_index])]
        if not active:
            continue
        scores: dict[str, float] = {}
        counts: dict[str, int] = {}
        for name in candidates:
            cumulative_sum, cumulative_count, available = history_arrays[name]
            left = max(0, current_index - window)
            right = current_index + 1
            count = int(cumulative_count[right] - cumulative_count[left])
            counts[name] = count
            if count >= minimum:
                if score_mode == "median":
                    # This slice contains only completed events in the
                    # bounded window, not any future outcome.
                    values = available[left:right]
                    values = values[values != 0.0]
                    scores[name] = float(np.median(values)) if len(values) else float("-inf")
                else:
                    scores[name] = float((cumulative_sum[right] - cumulative_sum[left]) / count)
        eligible = [name for name in active if name in scores]
        if not eligible:
            chosen = fallback if fallback in active else active[0]
        else:
            # Stable tie-break follows the pre-registered catalog order.
            chosen = max(eligible, key=lambda name: (scores[name], -list(candidates).index(name)))
        selected.iloc[current_index] = True
        route_counts[chosen] = route_counts.get(chosen, 0) + 1
        if len(route_trace) < 200:
            route_trace.append({"timestamp": timestamp.isoformat(), "active": active, "chosen": chosen, "scores": scores, "history_counts": counts})

    # The evaluator applies its own event-spacing contract.  Keep this local
    # guard for route diagnostics and deterministic counts.
    event_indices = _events(frame, selected, horizon, start, end)
    marker = pd.Series(False, index=frame.index)
    for timestamp in event_indices:
        marker.loc[timestamp] = True
    selected = marker
    return selected, {
        "config": config,
        "candidate_event_counts": {name: len(events) for name, events in event_map.items()},
        "route_counts": route_counts,
        "routed_event_count": len(event_indices),
        "trace_sample": route_trace,
    }


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_short_causal_mechanism_router_h{int(horizon)}_v1",
        timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0,
        sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
        entry_latency_bars=0,
    )


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50, top_configs: int = 3) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}
    tables = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({"family": "causal_mechanism_router", "mechanisms": list(MECHANISM_NAMES), "router_configs": list(ROUTER_CONFIGS)})
    selections: dict[str, Any] = {}
    validations: list[dict[str, Any]] = []

    for regime in REGIMES:
        selections[regime] = {}
        for horizon in HORIZONS:
            by_symbol: dict[str, dict[str, pd.Series]] = {}
            for symbol, frame in frames.items():
                regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
                candidates = _mechanism_signals(frame, regime_mask)
                x = _features(frame)
                # Ranker is fit on the training segment only.  Its threshold
                # is never recalibrated on recent or holdout data.
                choice = _select(frame, regime_mask, x, horizon=horizon, start=start, split=split, end=end)
                if choice:
                    candidates["ranker"] = _build_signal(frame, regime_mask, x, choice, start=start, end=end, horizon=horizon)
                else:
                    candidates["ranker"] = pd.Series(False, index=frame.index)
                by_symbol[symbol] = candidates

            config_rows: list[dict[str, Any]] = []
            for config in ROUTER_CONFIGS:
                train_values: list[float] = []
                holdout_values: list[float] = []
                full_values: list[float] = []
                diagnostics: dict[str, Any] = {}
                for symbol, frame in frames.items():
                    routed, diag = _causal_router(frame, by_symbol[symbol], horizon=horizon, start=start, end=end, config=config)
                    events = _events(frame, routed, horizon, start, end)
                    train_events = [event for event in events if event < split]
                    holdout_events = [event for event in events if event >= split]
                    train_values.extend([value for event in train_events if (value := _event_value(frame, event, horizon)) is not None])
                    holdout_values.extend([value for event in holdout_events if (value := _event_value(frame, event, horizon)) is not None])
                    full_values.extend([value for event in events if (value := _event_value(frame, event, horizon)) is not None])
                    diagnostics[symbol] = diag
                train = _stats(train_values); holdout = _stats(holdout_values); full = _stats(full_values)
                config_rows.append({"config": config, "train": train, "holdout": holdout, "full": full, "diagnostics": diagnostics})
            eligible = [row for row in config_rows if int(row["train"]["trades"]) >= 20]
            ordered = sorted(eligible or config_rows, key=lambda row: (-float(row["train"].get("net_bps") or -1e18), str(row["config"])))
            chosen = ordered[0] if ordered else None
            selections[regime][str(horizon)] = {"selected_config": chosen["config"] if chosen else None, "train": chosen["train"] if chosen else None, "holdout": chosen["holdout"] if chosen else None, "full": chosen["full"] if chosen else None, "tested_config_count": len(config_rows), "shortlist": [{"config": row["config"], "train": row["train"], "holdout": row["holdout"], "full": row["full"]} for row in ordered[:max(1, int(top_configs))]]}
            if not chosen:
                continue
            config = chosen["config"]
            signals: dict[str, pd.Series] = {}
            route_meta: dict[str, Any] = {}
            for symbol, frame in frames.items():
                signals[symbol], route_meta[symbol] = _causal_router(frame, by_symbol[symbol], horizon=horizon, start=start, end=end, config=config)
            spec = ExperimentSpec(
                experiment_id=f"short_70k_causal_mechanism_router_{regime}_{horizon}", candidate_id="SHORT_70K_CAUSAL_MECHANISM_ROUTER", candidate_version="short_70k_causal_mechanism_router_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4)
            )
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {"family": "causal_completed_outcome_mechanism_router", "regime": regime, "horizon_bars": int(horizon), "selected_config": config, "selection": "train_only_router_config; runtime_scores_use_only_completed_past_events", "mechanisms": list(MECHANISM_NAMES), "route_diagnostics": route_meta, "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}
            validations.append(result)

    return {"schema_version": "short_70k_causal_mechanism_router_v1", "report": "SHORT_70K_CAUSAL_MECHANISM_ROUTER", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"mechanisms": list(MECHANISM_NAMES), "router_configs": list(ROUTER_CONFIGS), "horizons": list(HORIZONS), "selection": "train_only", "target_bps_per_regime": TARGET_BPS, "no_promotion": True}, "selected_by_regime": selections, "canonical_validation": validations, "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "research target, not an acceptance gate"}, "report_hash": canonical_hash({"selected": selections, "validation": [(item.get("status"), item.get("mechanism_research", {}).get("regime"), item.get("mechanism_research", {}).get("horizon_bars")) for item in validations], "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=50)
    parser.add_argument("--top-configs", type=int, default=3)
    parser.add_argument("--save", default="analysis/reports/short_70k_causal_mechanism_router_1h_730d_20260901.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), top_configs=max(1, int(args.top_configs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for item in report["canonical_validation"]:
        full = item.get("pooled", {}).get("full", {}); recent = item.get("pooled", {}).get("recent_120d", {}); hold = item.get("pooled", {}).get("holdout", {}); meta = item.get("mechanism_research", {})
        print(meta.get("regime"), meta.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), round(float(recent.get("net_return_bps") or 0.0), 1), round(float(hold.get("net_return_bps") or 0.0), 1), item.get("status"), item.get("hard_failures"))


if __name__ == "__main__":
    main()
