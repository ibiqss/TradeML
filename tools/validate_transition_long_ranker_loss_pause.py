# -*- coding: utf-8 -*-
"""Canonical validation for the Transition LONG ranker with a causal loss pause.

This is a deliberately narrow follow-up to the q=.80 peer-context ranker:
after a realized losing trade closes, no new pooled-sleeve entry is accepted
for the declared cooldown window.  The overlay uses only prior realized
outcomes; it is not a future-looking filter and never changes trade returns.
Research-only: no candidate, bundle, approval, or live file is written.
"""
from __future__ import annotations

import argparse
import heapq
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    CONTEXT_REQUIREMENTS,
    ExperimentSpec,
    ExitSpec,
    frame_data_quality,
    _monte_carlo,
    _period_rows,
    _walk_forward,
    replay_events,
    save_report,
    summarize_rows,
)
from tools.validate_transition_long_ranker_context_gate import _fit_signal  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "TRANSITION"
HORIZON = 48
QUANTILE = 0.80
CONFIRMATION_DELAY = 2
LATENCY_GRID = (0, 1, 2, 4)


def _eligible(frame: pd.DataFrame, signal: pd.Series, *, start: pd.Timestamp, end: pd.Timestamp, horizon: int, latency: int) -> list[int]:
    regime = frame.attrs["_contract_regime_table"]["regime_id"].reindex(frame.index).eq(REGIME).fillna(False)
    mask = signal.reindex(frame.index).fillna(False).astype(bool) & (frame.index >= start) & (frame.index < end)
    raw = [int(frame.index.get_loc(item)) for item in frame.index[mask & regime]]
    if not raw:
        return []
    event = pd.Series(False, index=frame.index)
    for position in raw:
        event.iloc[position] = True
    selected = non_overlapping_event_index(frame, event, int(horizon) + int(latency))
    return [int(frame.index.get_loc(item)) for item in selected]


def _universe(frame: pd.DataFrame, *, horizon: int, latency: int, count: int) -> list[int]:
    regime = frame.attrs["_contract_regime_table"]["regime_id"].reindex(frame.index).eq(REGIME).fillna(False)
    last = len(frame) - int(latency) - int(horizon) - 1
    values = [int(i) for i in np.flatnonzero(regime.to_numpy()) if int(i) <= last]
    limit = max(300, min(1200, max(1, int(count)) * 3))
    if len(values) > limit:
        picks = np.linspace(0, len(values) - 1, num=limit, dtype=int)
        values = [values[int(i)] for i in picks]
    return values


def _rows_by_symbol(frames: Mapping[str, pd.DataFrame], signals: Mapping[str, pd.Series], spec: ExperimentSpec, *, latency: int, scenario: str) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    end = min(pd.Timestamp(frame.index.max()) for frame in frames.values())
    start = end - pd.Timedelta(days=730)
    for symbol, frame in frames.items():
        eligible = _eligible(frame, signals[symbol], start=start, end=end, horizon=spec.exit_spec.horizon_bars, latency=latency)
        rows = replay_events(frame, eligible, side=spec.side, profile=spec.execution_profile, exit_spec=spec.exit_spec, latency_bars=latency, scenario=scenario, timeframe=spec.timeframe)
        for row in rows:
            row.update({"symbol": symbol, "candidate_id": spec.candidate_id, "candidate_version": spec.candidate_version, "regime_id": spec.regime_id, "sleeve": spec.sleeve})
        result[symbol] = rows
    return result


def _apply_loss_pause(rows: Sequence[Mapping[str, Any]], pause_hours: int) -> list[dict[str, Any]]:
    """Apply a global pause only after a loss is known at its exit time."""
    ordered = sorted((dict(row) for row in rows), key=lambda row: (pd.Timestamp(row["signal_time"]), str(row.get("symbol", ""))))
    accepted: list[dict[str, Any]] = []
    pause_until = pd.Timestamp.min.tz_localize("UTC")
    pending: list[tuple[pd.Timestamp, int, float]] = []
    if pause_hours < 0:
        raise ValueError("pause_hours must be non-negative")
    for row in ordered:
        signal_time = pd.to_datetime(row.get("signal_available_at", row["signal_time"]), utc=True)
        # Only accepted positions whose outcome is already observable can
        # affect this decision. Scheduling a future loss is not realizing it.
        while pending and pending[0][0] <= signal_time:
            closed_at, _, pnl = heapq.heappop(pending)
            if pnl < 0:
                pause_until = max(pause_until, closed_at + pd.Timedelta(hours=int(pause_hours)))
        if signal_time < pause_until:
            row["portfolio_overlay"] = "GLOBAL_LOSS_PAUSE"
            row["overlay_decision"] = "SKIPPED_COOLDOWN"
            continue
        row["portfolio_overlay"] = "GLOBAL_LOSS_PAUSE"
        row["overlay_decision"] = "ACCEPTED"
        accepted.append(row)
        closed_at = pd.to_datetime(row.get("outcome_available_at", row["exit_time"]), utc=True)
        heapq.heappush(pending, (closed_at, len(accepted), float(row.get("net_return_bps", 0.0))))
    return accepted


def _overlay_summary(by_symbol: Mapping[str, Sequence[Mapping[str, Any]]], pause_hours: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pooled = [row for rows in by_symbol.values() for row in rows]
    accepted = _apply_loss_pause(pooled, pause_hours)
    per_symbol: dict[str, Any] = {}
    for symbol in by_symbol:
        per_symbol[symbol] = summarize_rows([row for row in accepted if row.get("symbol") == symbol])
    return accepted, per_symbol


def _random_control(frames: Mapping[str, pd.DataFrame], actual_by_symbol: Mapping[str, Sequence[Mapping[str, Any]]], spec: ExperimentSpec, *, latency: int, runs: int) -> dict[str, Any]:
    rng = np.random.default_rng(int(spec.random_seed))
    output: dict[str, Any] = {}
    for symbol, frame in frames.items():
        actual = list(actual_by_symbol.get(symbol, ()))
        count = len(actual)
        if count < 2:
            output[symbol] = {"status": "INSUFFICIENT", "real_event_count": count, "p90_net_bps": None}
            continue
        universe = _universe(frame, horizon=spec.exit_spec.horizon_bars, latency=latency, count=count)
        universe_rows = replay_events(frame, universe, side=spec.side, profile=spec.execution_profile, exit_spec=spec.exit_spec, latency_bars=latency, scenario=spec.scenario, timeframe=spec.timeframe)
        values = np.asarray([float(row.get("net_return_bps", 0.0)) for row in universe_rows], dtype=float)
        actual_net = float(sum(float(row.get("net_return_bps", 0.0)) for row in actual))
        if len(values) < count:
            output[symbol] = {"status": "INSUFFICIENT", "real_event_count": count, "universe_event_count": int(len(values)), "p90_net_bps": None}
            continue
        samples = [float(rng.choice(values, size=count, replace=False).sum()) for _ in range(max(1, int(runs)))]
        p90 = float(np.percentile(samples, 90))
        output[symbol] = {"status": "PASS" if actual_net > p90 else "FAIL", "actual_net_bps": actual_net, "p90_net_bps": p90, "real_event_count": count, "universe_event_count": int(len(values)), "sampling": "same_count_without_replacement_from_transition_universe", "runs": int(runs), "seed": int(spec.random_seed)}
    return output


def run(*, pause_hours: int = 48, random_runs: int = 1000, scope_days: int = 730, horizon: int = HORIZON, quantile: float = QUANTILE, confirmation_delay: int = CONFIRMATION_DELAY, gate_name: str = "peer_nonnegative") -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    end = min(pd.Timestamp(frame.index.max()) for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = start + (end - start) * 0.70
    signals: dict[str, pd.Series] = {}
    thresholds: dict[str, float] = {}
    for symbol, frame in frames.items():
        frame.attrs["symbol"] = symbol
        signals[symbol], thresholds[symbol] = _fit_signal(frame, start, split, end, horizon=int(horizon), quantile=float(quantile), gate_name=gate_name, confirmation_delay=int(confirmation_delay))
    profile = ExecutionProfile(profile_id=f"transition_long_ranker_{gate_name}_h{int(horizon)}_q{int(round(float(quantile)*100))}_loss_pause_v1", timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=30.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"), entry_latency_bars=0)
    exit_spec = ExitSpec(f"fixed_{int(horizon)}", int(horizon))
    spec = ExperimentSpec(experiment_id=f"transition_long_ranker_{gate_name}_h{int(horizon)}_q{int(round(float(quantile)*100))}_confirm{int(confirmation_delay)}_loss_pause_{pause_hours}h_730d", candidate_id="TRANSITION_LONG_RANKER_CONTEXT_GATE_LOSS_PAUSE", candidate_version="research_v2", sleeve="transition_long_research", side="LONG", timeframe="1h", regime_id=REGIME, symbols=SYMBOLS, execution_profile=profile, exit_spec=exit_spec, data_snapshot_id=canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()}), context_snapshot_id=canonical_hash({"features": "short_70k_causal_ranker.BASE_FEATURES", "model": "HistGradientBoostingRegressor", "gate": gate_name, "quantile": float(quantile), "confirmation_delay": int(confirmation_delay), "portfolio_overlay": "global_loss_pause_after_realized_loss"}), holdout_days=round(scope_days * 0.30), recent_days=120, random_runs=max(10, int(random_runs)), random_seed=20260902, latency_grid=LATENCY_GRID, base_latency_bars=0)
    valid, errors = profile.validate()
    errors.extend(spec.exit_spec.validate())
    missing = {symbol: [name for name in spec.execution_profile.required_context if name in CONTEXT_REQUIREMENTS and not set(CONTEXT_REQUIREMENTS[name]).issubset(frames[symbol].columns)] for symbol in SYMBOLS}
    if any(missing.values()):
        errors.extend(f"context_missing:{symbol}:{name}" for symbol, values in missing.items() for name in values)
    quality = {symbol: frame_data_quality(frames[symbol], timeframe=spec.timeframe) for symbol in SYMBOLS}
    errors.extend(f"data_gap:{symbol}" for symbol, value in quality.items() if int(value.get("gap_count", 0)) > 0)
    if errors:
        return {"status": "NON_COMPARABLE", "errors": errors, "spec": spec.to_dict()}

    base_by_symbol = _rows_by_symbol(frames, signals, spec, latency=0, scenario="base")
    pooled_rows, per_symbol = _overlay_summary(base_by_symbol, int(pause_hours))
    pooled_rows.sort(key=lambda row: row["signal_time"])
    recent = _period_rows(pooled_rows, end=end, days=spec.recent_days)
    holdout = _period_rows(pooled_rows, end=end, days=spec.holdout_days)
    stressed_by_symbol = _rows_by_symbol(frames, signals, spec, latency=0, scenario="stress")
    stressed_rows, _ = _overlay_summary(stressed_by_symbol, int(pause_hours))
    full = summarize_rows(pooled_rows)
    recent_summary = summarize_rows(recent)
    holdout_summary = summarize_rows(holdout)
    stress_summary = summarize_rows(stressed_rows)

    latency_controls: dict[str, Any] = {}
    for latency in LATENCY_GRID:
        rows_by_symbol = _rows_by_symbol(frames, signals, spec, latency=latency, scenario="base")
        accepted, _ = _overlay_summary(rows_by_symbol, int(pause_hours))
        summary = summarize_rows(accepted)
        latency_controls[str(latency)] = {"summary": summary, "better_than_base": bool(latency != 0 and summary["net_return_bps"] > full["net_return_bps"])}
    better_latency = [int(k) for k, value in latency_controls.items() if value["better_than_base"]]
    random_controls = _random_control(frames, {s: [row for row in pooled_rows if row.get("symbol") == s] for s in SYMBOLS}, spec, latency=0, runs=random_runs)
    wf = _walk_forward(recent)
    mc = _monte_carlo(recent, max(10, int(random_runs)), spec.random_seed)
    gates = {
        "contract_valid": {"status": "PASS" if valid else "FAIL", "details": profile.to_dict()},
        "minimum_closed_trades": {"status": "PASS" if full["trade_count"] >= 80 else "FAIL", "value": full["trade_count"], "required": 80},
        "full_pf": {"status": "PASS" if full["pf"] is not None and full["pf"] >= 1.2 else "FAIL", "value": full["pf"]},
        "recent_positive": {"status": "PASS" if recent_summary["net_return_bps"] > 0 else "FAIL", "value": recent_summary["net_return_bps"]},
        "holdout_positive": {"status": "PASS" if holdout_summary["net_return_bps"] > 0 else "FAIL", "value": holdout_summary["net_return_bps"]},
        "stress_positive": {"status": "PASS" if stress_summary["net_return_bps"] > 0 else "FAIL", "value": stress_summary["net_return_bps"]},
        "no_better_explicit_latency": {"status": "PASS" if not better_latency else "FAIL", "better_latency_bars": better_latency},
        "random_p90_beaten": {"status": "PASS" if all(item.get("status") == "PASS" for item in random_controls.values()) else "FAIL", "by_symbol": random_controls},
        "walk_forward": wf,
        "monte_carlo": mc,
    }
    hard_failures = [key for key, value in gates.items() if isinstance(value, dict) and value.get("status") == "FAIL"]
    return {
        "schema_version": "transition_long_loss_pause_validation_v1",
        "status": "PASS" if not hard_failures else "RESEARCH_MORE",
        "spec": spec.to_dict(),
        "quality": quality,
        "portfolio_overlay": {"name": "global_loss_pause_after_realized_loss", "pause_hours": int(pause_hours), "scope": "pooled_BTC_ETH_SOL", "trigger": "accepted_trade_net_return_bps < 0 at exit_time", "decision_time": "subsequent_signal_time", "causal": True},
        "research_mechanism": {"name": "causal_ranker_with_context_gate_and_loss_pause", "base_gate": gate_name, "confirmation_delay_bars": int(confirmation_delay), "horizon_bars": int(horizon), "quantile": float(quantile), "thresholds": thresholds, "scope_days": scope_days, "target_net_bps": 70000.0, "target_is_not_acceptance_gate": True},
        "pooled": {"full": full, "recent_120d": recent_summary, "holdout": holdout_summary, "stress": stress_summary},
        "per_symbol": per_symbol,
        "latency_controls": latency_controls,
        "random_controls": random_controls,
        "walk_forward": wf,
        "monte_carlo": mc,
        "gates": gates,
        "hard_failures": hard_failures,
        "overlay_diagnostics": {"base_candidates": int(sum(len(v) for v in base_by_symbol.values())), "accepted": len(pooled_rows), "skipped_cooldown": int(sum(len(v) for v in base_by_symbol.values()) - len(pooled_rows)), "stress_accepted": len(stressed_rows)},
        "trades": pooled_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pause-hours", type=int, choices=(24, 36, 48, 60, 72), default=48)
    parser.add_argument("--horizon", type=int, choices=(12, 24, 48, 72, 96), default=HORIZON)
    parser.add_argument("--quantile", type=float, choices=(0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90), default=QUANTILE)
    parser.add_argument("--confirmation-delay", type=int, choices=(0, 1, 2, 4), default=CONFIRMATION_DELAY)
    parser.add_argument("--gate", choices=("peer_nonnegative", "peer_strong_10", "peer_strong_25", "flow_peer", "flow_peer_oi_up", "flow_peer_oi_stable", "flow_relative", "peer_relative", "peer_rel_strong", "sponsored_reclaim", "accepted_context"), default="peer_nonnegative")
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--random-runs", type=int, default=1000)
    parser.add_argument("--save", default="analysis/reports/transition_long_ranker_loss_pause_730d_20260903.json")
    args = parser.parse_args()
    report = run(pause_hours=args.pause_hours, random_runs=max(10, args.random_runs), scope_days=max(180, args.scope_days), horizon=args.horizon, quantile=args.quantile, confirmation_delay=args.confirmation_delay, gate_name=args.gate)
    path = save_report(report, args.save)
    pooled = report.get("pooled", {})
    print("Saved:", path)
    print("status", report.get("status"), "full", pooled.get("full"), "holdout", pooled.get("holdout"), "recent", pooled.get("recent_120d"), "stress", pooled.get("stress"))
    print("overlay", report.get("portfolio_overlay"), report.get("overlay_diagnostics"))
    print("gates", report.get("gates"))


if __name__ == "__main__":
    main()
