# -*- coding: utf-8 -*-
"""Validate a Transition LONG episode hypothesis with the canonical replay.

This is a research-only validator.  It deliberately does not create a
strategy candidate, bundle, live configuration, or shadow runtime.  The
episode entry rule is imported from the discovery lab, while all execution
metrics and controls come from the shared contract-native replay engine.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    _non_overlapping_signal_indices,
    evaluate_experiment,
    replay_events,
    save_report,
    summarize_rows,
)
from tools.transition_episode_long_search import (  # noqa: E402
    ENTRY_WINDOWS,
    SYMBOLS,
    _catalog,
    _episodes,
    _episode_positions,
    _load_frames,
    _non_overlapping_positions,
    _prepare,
    _returns,
)


REPORT_VERSION = "transition_episode_long_candidate_validation_v1"
REGIME = "TRANSITION"
BASE_COST_BPS = 20.0
STRESS_EXTRA_BPS = 40.0
MECHANISMS = (
    "episode_breakout_sponsored",
    # Pre-registered neighborhood from the causal grid: the same breakout
    # mechanism with a modest (1%) OI tolerance and a 0.55 close-location
    # acceptance floor.  It is validated separately, never silently merged
    # into the original mechanism.
    "episode_breakout_sponsored_relaxed",
    "episode_transition_continuation_union",
    "episode_breakout_acceptance",
    "episode_onset_bull",
    "episode_ema_reacceleration",
)
WINDOWS = (12, 24)
HORIZONS = (960, 1440)
SHIFT_GRID = (-4, -2, -1, 1, 2, 4)


def _stats(values: list[float] | np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None, "win_rate": None, "max_dd_bps": 0.0}
    wins = values[values > 0.0]
    losses = values[values < 0.0]
    eq = np.cumsum(values)
    dd = np.maximum.accumulate(eq) - eq
    return {
        "trades": int(len(values)),
        "net_bps": float(values.sum()),
        "avg_bps": float(values.mean()),
        "pf": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
        "win_rate": float((values > 0.0).mean()),
        "max_dd_bps": float(dd.max()) if len(dd) else 0.0,
    }


def _pooled(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return summarize_rows(rows)


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_transition_episode_h{horizon}_v1",
        timeframe="1h",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        # The discovery extension used 20 bps base and 60 bps stress total.
        # The shared evaluator treats this field as the extra stress cost.
        stress_bps=STRESS_EXTRA_BPS,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
        entry_latency_bars=0,
    )


def _scope_signal(frame: pd.DataFrame, mechanism: str, window: int, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    if mechanism in {"episode_breakout_sponsored_relaxed", "episode_transition_continuation_union"}:
        condition = (
            (frame["close"] > frame["high48_prev"])
            & (frame["close_location"] >= 0.55)
            & (frame["range_ratio"] >= 1.10)
            & (frame["rvol20"] >= 1.0)
            & (frame["flow_delta"] >= 0.0)
            & (frame["oi_pct_6"] >= -0.01)
            & (frame["peer_basket_return_24"] >= 0.0)
        )
        if mechanism == "episode_transition_continuation_union":
            condition = condition | (frame["ema_reaccel"] & frame["bull"])
    else:
        condition = _catalog(frame)[mechanism]
    positions = [p for p in _episode_positions(frame, condition, window) if start <= frame.index[p] <= end]
    signal = pd.Series(False, index=frame.index)
    if positions:
        signal.iloc[np.asarray(positions, dtype=int)] = True
    return signal


def _full_walk_forward(rows: list[dict[str, Any]], windows: int = 6) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: row["signal_time"])
    if len(ordered) < windows:
        return {"status": "INSUFFICIENT", "positive_windows": 0, "windows": windows, "required_positive": windows - 1}
    chunks = np.array_split(np.arange(len(ordered)), windows)
    folds = []
    for index, chunk in enumerate(chunks, 1):
        fold_rows = [ordered[int(i)] for i in chunk]
        summary = summarize_rows(fold_rows)
        folds.append({"fold": index, **summary})
    positives = sum(float(item["net_return_bps"]) > 0 for item in folds)
    required = max(1, windows - 1)
    return {"status": "PASS" if positives >= required else "FAIL", "positive_windows": int(positives), "windows": windows, "required_positive": required, "folds": folds}


def _full_monte_carlo(rows: list[dict[str, Any]], runs: int = 5000, seed: int = 20260902) -> dict[str, Any]:
    values = np.asarray([float(row.get("net_return_bps", 0.0)) for row in rows], dtype=float)
    if len(values) < 2:
        return {"status": "INSUFFICIENT", "runs": runs, "p05_final_bps": None}
    rng = np.random.default_rng(seed)
    paths = rng.choice(values, size=(runs, len(values)), replace=True).sum(axis=1)
    p05 = float(np.percentile(paths, 5))
    return {"status": "PASS" if p05 > 0 else "FAIL", "runs": runs, "seed": seed, "p05_final_bps": p05, "p50_final_bps": float(np.percentile(paths, 50)), "terminal_positive_rate": float((paths > 0).mean())}


def _shifted_controls(
    frames: dict[str, pd.DataFrame],
    signals: dict[str, pd.Series],
    profile: ExecutionProfile,
    exit_spec: ExitSpec,
) -> dict[str, Any]:
    pooled: dict[str, Any] = {}
    for shift in SHIFT_GRID:
        rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            regime = frame.attrs["_contract_regime_table"]["regime_id"].reindex(frame.index).eq(REGIME)
            shifted = signals[symbol].shift(int(shift)).fillna(False).astype(bool)
            raw = [int(i) for i in np.flatnonzero((shifted & regime).to_numpy())]
            eligible = _non_overlapping_signal_indices(frame, raw, horizon_bars=exit_spec.horizon_bars)
            replayed = replay_events(frame, eligible, side="LONG", profile=profile, exit_spec=exit_spec, scenario="base", timeframe="1h")
            for row in replayed:
                row["symbol"] = symbol
            rows.extend(replayed)
        rows.sort(key=lambda row: row["signal_time"])
        pooled[str(shift)] = _pooled(rows)
    return pooled


def _concentration(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = sorted((float(row.get("net_return_bps", 0.0)) for row in rows), reverse=True)
    total = float(sum(values))
    if not values or total == 0:
        return {"top_1_share_pct": None, "top_3_share_pct": None, "top_1_bps": None, "top_3_bps": None}
    return {"top_1_bps": values[0], "top_3_bps": float(sum(values[:3])), "top_1_share_pct": float(values[0] / total * 100.0), "top_3_share_pct": float(sum(values[:3]) / total * 100.0)}


def _episode_random_control(
    frames: dict[str, pd.DataFrame],
    signals: dict[str, pd.Series],
    window: int,
    horizon: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
    runs: int = 1000,
) -> dict[str, Any]:
    """Randomize within the same transition episodes, not across all bars.

    The generic evaluator's random control draws from every TRANSITION bar.
    That is useful for ordinary bar signals but is an intentionally harsher
    null for an episode strategy: it lets the null enter before the episode's
    declared confirmation window.  This companion control preserves the
    episode policy and the actual per-symbol trade count, making the result
    auditable rather than silently replacing the generic gate.
    """

    rng = np.random.default_rng(20260902)
    actual_by_symbol: dict[str, tuple[list[int], np.ndarray]] = {}
    episode_ranges: dict[str, list[tuple[int, int]]] = {}
    for symbol, frame in frames.items():
        raw = [p for p in _episode_positions(frame, signals[symbol], window) if start <= frame.index[p] <= end]
        actual = _non_overlapping_positions(raw, horizon)
        vals, _ = _returns(frame, actual, horizon, BASE_COST_BPS)
        actual_by_symbol[symbol] = (actual, vals)
        ranges: list[tuple[int, int]] = []
        for episode_start, episode_end in _episodes(frame):
            lo = max(int(episode_start), int(frame.index.searchsorted(start, side="left")))
            hi = min(int(episode_end), int(frame.index.searchsorted(end, side="right") - 1), int(episode_start) + int(window) - 1)
            if lo <= hi and lo + horizon < len(frame):
                ranges.append((lo, hi))
        episode_ranges[symbol] = ranges
    target_counts = {symbol: len(values) for symbol, (_, values) in actual_by_symbol.items()}
    actual_total = float(sum(float(values.sum()) for _, values in actual_by_symbol.values()))
    random_totals: list[float] = []
    for _ in range(max(1, int(runs))):
        total = 0.0
        valid = True
        for symbol, frame in frames.items():
            target = target_counts[symbol]
            if target == 0:
                continue
            ranges = episode_ranges[symbol]
            if len(ranges) < target:
                valid = False
                break
            sampled = [int(rng.integers(lo, hi + 1)) for lo, hi in ranges]
            selected = _non_overlapping_positions(sampled, horizon)
            if len(selected) < target:
                valid = False
                break
            selected = sorted(int(item) for item in rng.choice(np.asarray(selected, dtype=int), size=target, replace=False))
            vals, _ = _returns(frame, selected, horizon, BASE_COST_BPS)
            if len(vals) != target:
                valid = False
                break
            total += float(vals.sum())
        if valid:
            random_totals.append(total)
    if not random_totals:
        return {"status": "INSUFFICIENT", "runs": int(runs), "actual_net_bps": actual_total, "p90_net_bps": None, "episode_policy": "one random position per transition episode within declared entry window"}
    p90 = float(np.percentile(random_totals, 90))
    return {"status": "PASS" if actual_total > p90 else "FAIL", "runs": int(runs), "seed": 20260902, "actual_net_bps": actual_total, "p90_net_bps": p90, "valid_runs": len(random_totals), "episode_policy": "one random position per transition episode within declared entry window", "actual_trades_by_symbol": target_counts}


def run(scope_days: int = 1800, random_runs: int = 250) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    for symbol in SYMBOLS:
        frames[symbol] = _prepare(frames[symbol])
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    holdout_days = max(1, int(round(scope_days * 0.30)))
    results: list[dict[str, Any]] = []
    for mechanism in MECHANISMS:
        for window in WINDOWS:
            signals = {symbol: _scope_signal(frame, mechanism, window, start, end) for symbol, frame in frames.items()}
            for horizon in HORIZONS:
                profile = _profile(horizon)
                exit_spec = ExitSpec(f"fixed_{horizon}", horizon)
                data_snapshot = canonical_hash({symbol: {"rows": len(frame), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()} for symbol, frame in frames.items()})
                spec = ExperimentSpec(
                    experiment_id=f"transition_episode_{mechanism}_w{window}_h{horizon}",
                    candidate_id="TRANSITION_EPISODE_LONG_RESEARCH",
                    candidate_version=REPORT_VERSION,
                    sleeve="transition_long_research",
                    side="LONG",
                    timeframe="1h",
                    regime_id=REGIME,
                    symbols=SYMBOLS,
                    execution_profile=profile,
                    exit_spec=exit_spec,
                    data_snapshot_id=data_snapshot,
                    context_snapshot_id=canonical_hash({symbol: "aggtrade_oi_funding_1h" for symbol in SYMBOLS}),
                    holdout_days=holdout_days,
                    random_runs=max(10, int(random_runs)),
                    random_seed=20260902,
                    latency_grid=(0, 1, 2, 4),
                )
                result = evaluate_experiment(frames, signals, spec)
                trades = result.get("trades", [])
                result["research_mechanism"] = {"mechanism": mechanism, "entry_window_bars": window, "horizon_bars": horizon, "episode_policy": "first confirmation per transition episode per symbol", "selection": "pre-registered mechanism/window/horizon validation grid", "target_net_bps": 70000.0, "target_is_not_acceptance_gate": True}
                result["concentration"] = _concentration(trades)
                result["full_walk_forward"] = _full_walk_forward(trades)
                result["full_monte_carlo"] = _full_monte_carlo(trades)
                result["shifted_controls"] = _shifted_controls(frames, signals, profile, exit_spec)
                result["episode_random_control"] = _episode_random_control(frames, signals, window, horizon, start, end)
                result["shifted_actual_net_bps"] = float(result.get("pooled", {}).get("full", {}).get("net_return_bps") or 0.0)
                result["shifted_better_than_actual"] = [shift for shift, summary in result["shifted_controls"].items() if float(summary.get("net_return_bps") or 0.0) > result["shifted_actual_net_bps"]]
                results.append(result)
                pooled = result.get("pooled", {}).get("full", {})
                print(mechanism, f"w{window}", f"h{horizon}", "status", result.get("status"), "n", pooled.get("trade_count"), "net", round(float(pooled.get("net_return_bps") or 0.0), 1), "hold", round(float(result.get("pooled", {}).get("holdout", {}).get("net_return_bps") or 0.0), 1), "recent", round(float(result.get("pooled", {}).get("recent_120d", {}).get("net_return_bps") or 0.0), 1), "shift_better", result["shifted_better_than_actual"], flush=True)
    return {
        "schema_version": REPORT_VERSION,
        "report": "TRANSITION_EPISODE_LONG_CANDIDATE_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "regime": REGIME,
        "side": "LONG_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"scope_days": scope_days, "start": start.isoformat(), "holdout_days": holdout_days, "end": end.isoformat()},
        "cost_model": {"base_round_trip_bps": BASE_COST_BPS, "stress_extra_bps": STRESS_EXTRA_BPS, "stress_round_trip_bps": BASE_COST_BPS + STRESS_EXTRA_BPS},
        "selection_policy": "validation only; no holdout selection; no promotion",
        "results": results,
        "report_hash": canonical_hash({"scope": {"start": start.isoformat(), "end": end.isoformat()}, "results": results}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=1800)
    parser.add_argument("--random-runs", type=int, default=250)
    parser.add_argument("--save", default="analysis/reports/transition_episode_long_candidate_validation_1800d_20260902.json")
    args = parser.parse_args()
    report = run(max(180, int(args.scope_days)), max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} results={len(report['results'])}")


if __name__ == "__main__":
    main()
