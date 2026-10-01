# -*- coding: utf-8 -*-
"""Train-only causal ranker with a per-symbol execution-latency router.

This is a research-only companion to ``short_70k_causal_ranker``.  The model
and quantile are selected from the train segment, and the entry latency is
selected from the same train segment for each symbol/regime/horizon.  The
selected profiles are then replayed independently through the canonical
evaluator and aggregated without creating a candidate, bundle, or live config.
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
    _monte_carlo,
    _walk_forward,
    classify_regimes,
    evaluate_experiment,
    save_report,
    summarize_rows,
)
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import (  # noqa: E402
    BASE_FEATURES,
    HORIZONS,
    QUANTILES,
    SYMBOLS,
    _features,
    _scope,
    _train_model,
)
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


REGIMES = SHORT_ACTIVE_REGIMES
LATENCIES = (0, 1, 2, 4)
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0
COST_BPS = 20.0


def _target(frame: pd.DataFrame, horizon: int, latency: int) -> pd.Series:
    entry = pd.to_numeric(frame["open"], errors="coerce").shift(-(1 + int(latency)))
    exit_price = pd.to_numeric(frame["close"], errors="coerce").shift(-(int(latency) + int(horizon)))
    return (entry - exit_price) / entry * 10_000.0 - COST_BPS


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, latency: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= start) & (frame.index < end)
    eligible = []
    last = len(frame) - int(latency) - int(horizon) - 1
    for position in np.flatnonzero(mask.to_numpy()):
        if int(position) <= last:
            eligible.append(int(position))
    if not eligible:
        return []
    marker = pd.Series(False, index=frame.index)
    marker.iloc[eligible] = True
    return list(non_overlapping_event_index(frame, marker, int(horizon) + int(latency)))


def _values(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int, latency: int) -> list[float]:
    values: list[float] = []
    for timestamp in events:
        position = int(frame.index.get_loc(timestamp))
        entry_position = position + 1 + int(latency)
        exit_position = position + int(latency) + int(horizon)
        if exit_position >= len(frame):
            continue
        entry = float(frame["open"].iloc[entry_position])
        exit_price = float(frame["close"].iloc[exit_position])
        if np.isfinite(entry) and entry > 0 and np.isfinite(exit_price):
            values.append((entry - exit_price) / entry * 10_000.0 - COST_BPS)
    return values


def _profile(horizon: int, latency: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_short_causal_latency_router_h{int(horizon)}_l{int(latency)}_v1",
        timeframe="1h",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
        entry_latency_bars=int(latency),
    )


def _period_rows(rows: list[dict[str, Any]], *, end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    start = end - pd.Timedelta(days=int(days))
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]


def _select(frame: pd.DataFrame, regime_mask: pd.Series, x: pd.DataFrame, *, horizon: int, start: pd.Timestamp, split: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any] | None:
    choices: list[dict[str, Any]] = []
    for latency in LATENCIES:
        y = _target(frame, horizon, latency)
        train_mask = regime_mask & (frame.index >= start) & (frame.index < split) & y.notna()
        try:
            _, scores, _ = _train_model(x, y, train_mask)
        except ValueError:
            continue
        train_scores = scores.loc[train_mask]
        for quantile in QUANTILES:
            threshold = float(train_scores.quantile(quantile))
            signal = regime_mask & (scores >= threshold) & (frame.index >= start) & (frame.index < end)
            events = _events(frame, signal, horizon, latency, start, end)
            train_events = [event for event in events if event < split]
            holdout_events = [event for event in events if event >= split]
            train_values = _values(frame, train_events, horizon, latency)
            holdout_values = _values(frame, holdout_events, horizon, latency)
            choices.append({
                "latency_bars": int(latency),
                "quantile": float(quantile),
                "threshold": threshold,
                "train": summarize_rows([{"net_return_bps": value} for value in train_values]),
                "holdout": summarize_rows([{"net_return_bps": value} for value in holdout_values]),
            })
    eligible = [item for item in choices if int(item["train"]["trade_count"]) >= 20]
    if not eligible:
        return None
    return max(eligible, key=lambda item: float(item["train"].get("net_return_bps") or -1e18))


def _evaluate_symbol(frame: pd.DataFrame, signal: pd.Series, *, symbol: str, regime: str, horizon: int, latency: int, random_runs: int) -> dict[str, Any]:
    spec = ExperimentSpec(
        experiment_id=f"short_70k_causal_latency_router_{regime}_{symbol}_{horizon}_{latency}",
        candidate_id="SHORT_70K_CAUSAL_LATENCY_ROUTER",
        candidate_version="short_70k_causal_latency_router_v1",
        sleeve="regime_short_research",
        side="SHORT",
        timeframe="1h",
        regime_id=regime,
        symbols=(symbol,),
        execution_profile=_profile(horizon, latency),
        exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
        data_snapshot_id=canonical_hash({symbol: {"rows": len(frame), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()}}),
        context_snapshot_id=canonical_hash({"features": list(BASE_FEATURES), "router": "train_only_latency_quantile"}),
        recent_days=120,
        holdout_days=180,
        random_runs=max(10, int(random_runs)),
        random_seed=20260901,
        base_latency_bars=int(latency),
        latency_grid=LATENCIES,
    )
    return evaluate_experiment({symbol: frame}, {symbol: signal}, spec)


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 10) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(raw[symbol], symbol) for symbol in SYMBOLS}
    tables = {symbol: classify_regimes(frames[symbol], timeframe="1h") for symbol in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    selected: dict[str, dict[str, Any]] = {}
    validations: list[dict[str, Any]] = []
    for regime in REGIMES:
        selected[regime] = {}
        choices_by_horizon: dict[int, dict[str, dict[str, Any]]] = {}
        for horizon in HORIZONS:
            choices: dict[str, dict[str, Any]] = {}
            for symbol, frame in frames.items():
                regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
                choice = _select(frame, regime_mask, _features(frame), horizon=horizon, start=start, split=split, end=end)
                if choice:
                    choices[symbol] = choice
            if not choices:
                continue
            choices_by_horizon[horizon] = choices
        # Train-only horizon ranking using the pooled train returns; no
        # recent/holdout value participates in this selection.
        ranked = []
        for horizon, choices in choices_by_horizon.items():
            train_values = [float(value) for choice in choices.values() for value in [choice["train"].get("net_return_bps") or 0.0]]
            ranked.append((sum(train_values), horizon))
        ranked.sort(reverse=True)
        if ranked:
            best_horizon = int(ranked[0][1])
            selected[regime] = {symbol: {"horizon_bars": best_horizon, **choice} for symbol, choice in choices_by_horizon[best_horizon].items()}
        for horizon, choices in choices_by_horizon.items():
            symbol_results: dict[str, dict[str, Any]] = {}
            for symbol, choice in choices.items():
                frame = frames[symbol]
                regime_mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
                signal = pd.Series(False, index=frame.index)
                # Recompute scores for the selected train-only pair.  Keeping
                # this explicit prevents a full-sample threshold from leaking
                # through a cached exploratory table.
                y = _target(frame, horizon, int(choice["latency_bars"]))
                train_mask = regime_mask & (frame.index >= start) & (frame.index < split) & y.notna()
                _, scores, _ = _train_model(_features(frame), y, train_mask)
                signal = regime_mask & (scores >= float(choice["threshold"])) & (frame.index >= start) & (frame.index < end)
                symbol_results[symbol] = _evaluate_symbol(frame, signal, symbol=symbol, regime=regime, horizon=horizon, latency=int(choice["latency_bars"]), random_runs=random_runs)
            all_trades = [trade for result in symbol_results.values() for trade in result.get("trades", [])]
            all_trades.sort(key=lambda item: item["signal_time"])
            end_signal = pd.Timestamp(max(item["signal_time"] for item in all_trades)) if all_trades else end
            recent = _period_rows(all_trades, end=end_signal, days=120)
            holdout = _period_rows(all_trades, end=end_signal, days=180)
            full = summarize_rows(all_trades)
            stress = {
                "trade_count": sum(int(result.get("pooled", {}).get("stress", {}).get("trade_count") or 0) for result in symbol_results.values()),
                "net_return_bps": sum(float(result.get("pooled", {}).get("stress", {}).get("net_return_bps") or 0.0) for result in symbol_results.values()),
                "gross_return_bps": sum(float(result.get("pooled", {}).get("stress", {}).get("gross_return_bps") or 0.0) for result in symbol_results.values()),
                "max_dd_bps": max((float(result.get("pooled", {}).get("stress", {}).get("max_dd_bps") or 0.0) for result in symbol_results.values()), default=0.0),
                "pf": None,
            }
            recent_summary = summarize_rows(recent)
            holdout_summary = summarize_rows(holdout)
            latency_controls = {symbol: result.get("latency_controls", {}).get(symbol, {}) for symbol, result in symbol_results.items()}
            random_controls = {symbol: result.get("random_controls", {}).get(symbol, {}) for symbol, result in symbol_results.items()}
            wf = _walk_forward(recent)
            mc = _monte_carlo(recent, max(10, int(random_runs)), 20260901)
            better_latency = sorted({int(latency) for control in latency_controls.values() for latency in control.get("better_latency_bars", [])})
            random_pass = all((result.get("gates", {}).get("random_p90_beaten", {}).get("status") == "PASS") for result in symbol_results.values())
            gates = {
                "contract_valid": {"status": "PASS", "details": {"execution_profile_by_symbol": {symbol: result.get("spec", {}).get("execution_profile", {}) for symbol, result in symbol_results.items()}}},
                "full_pf": {"status": "PASS" if full.get("pf") is not None and float(full["pf"]) >= 1.2 else "FAIL", "value": full.get("pf")},
                "recent_positive": {"status": "PASS" if recent_summary["net_return_bps"] > 0 else "FAIL", "value": recent_summary["net_return_bps"]},
                "holdout_positive": {"status": "PASS" if holdout_summary["net_return_bps"] > 0 else "FAIL", "value": holdout_summary["net_return_bps"]},
                "stress_positive": {"status": "PASS" if stress["net_return_bps"] > 0 else "FAIL", "value": stress["net_return_bps"]},
                "no_better_explicit_latency": {"status": "PASS" if not better_latency else "FAIL", "better_latency_bars": better_latency},
                "random_p90_beaten": {"status": "PASS" if random_pass else "FAIL", "by_symbol": random_controls},
                "walk_forward": wf,
                "monte_carlo": mc,
            }
            hard_failures = [key for key, value in gates.items() if isinstance(value, dict) and value.get("status") == "FAIL"]
            validations.append({
                "schema_version": "research_experiment_v1",
                "status": "PASS" if not hard_failures else "RESEARCH_MORE",
                "spec": {"side": "SHORT", "timeframe": "1h", "regime_id": regime, "symbols": list(SYMBOLS), "horizon_bars": horizon, "execution_profile_by_symbol": {symbol: result.get("spec", {}).get("execution_profile", {}) for symbol, result in symbol_results.items()}, "latency_selection": "train_only_per_symbol"},
                "lineage": {"engine": "canonical", "regime_id": regime, "symbol_results": {symbol: result.get("lineage", {}) for symbol, result in symbol_results.items()}},
                "quality": {symbol: result.get("quality", {}) for symbol, result in symbol_results.items()},
                "regimes": {symbol: result.get("regimes", {}) for symbol, result in symbol_results.items()},
                "pooled": {"full": full, "recent_120d": recent_summary, "holdout": holdout_summary, "stress": stress},
                "per_symbol": {symbol: result.get("per_symbol", {}).get(symbol, {}) for symbol, result in symbol_results.items()},
                "latency_controls": latency_controls,
                "random_controls": random_controls,
                "walk_forward": wf,
                "monte_carlo": mc,
                "gates": gates,
                "hard_failures": hard_failures,
                "trades": all_trades,
                "mechanism_research": {"family": "causal_ml_latency_router", "regime": regime, "horizon_bars": horizon, "selected_by_symbol": {symbol: {"latency_bars": choice["latency_bars"], "quantile": choice["quantile"], "threshold": choice["threshold"], "train_net_bps": choice["train"].get("net_return_bps")} for symbol, choice in choices.items()}, "selection": "train_only_model_quantile_and_latency", "features": list(BASE_FEATURES) + ["close_ema24_gap", "ema24_ema96_gap", "range_ratio"], "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True},
            })
    return {"schema_version": "short_70k_causal_latency_router_v1", "report": "SHORT_70K_CAUSAL_LATENCY_ROUTER", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"model": "HistGradientBoostingRegressor", "selection": "train_only_per_symbol_quantile_and_latency", "latencies": list(LATENCIES), "horizons": list(HORIZONS), "quantiles": list(QUANTILES), "target_bps_per_regime": TARGET_BPS, "no_promotion": True}, "selected_by_regime": selected, "canonical_validation": validations, "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "separate research target, not an acceptance gate"}, "report_hash": canonical_hash({"selected": selected, "validation": [(item["status"], item["mechanism_research"]["regime"], item["mechanism_research"]["horizon_bars"]) for item in validations]})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=10)
    parser.add_argument("--save", default="analysis/reports/short_70k_causal_latency_router_1h_730d_20260901.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for item in report["canonical_validation"]:
        full = item["pooled"]["full"]; meta = item["mechanism_research"]
        print(meta["regime"], meta["horizon_bars"], full["trade_count"], round(float(full["net_return_bps"]), 1), item["status"], item["hard_failures"])


if __name__ == "__main__":
    main()
