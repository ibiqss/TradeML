# -*- coding: utf-8 -*-
"""Research-only validation of independent TRANSITION LONG ignition motifs.

This lab is intentionally separate from ``breakout_short_cover`` and from the
existing sponsored-breakout search.  It asks whether a transition becomes
tradeable through (1) cross-asset breadth ignition, (2) VWAP re-acceleration,
or (3) a post-compression expansion.  All predicates use the closed signal
candle; the canonical evaluator supplies next-open entry and non-overlap.

The script is an evidence producer only.  It never writes candidates, shadow
bundles, live configuration, or orders.
"""
from __future__ import annotations

import argparse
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
    evaluate_experiment,
    save_report,
)
from tools.transition_episode_long_search import SYMBOLS, _load_frames, _prepare  # noqa: E402


REPORT_VERSION = "transition_long_ignition_validation_v1"
REGIME = "TRANSITION"
HORIZONS = (720, 1440)
ENTRY_WINDOWS = (24, 48)


def _add_cross_asset_features(frames: dict[str, pd.DataFrame]) -> None:
    """Add causal 6/12/24-bar breadth and relative-strength features in place."""

    returns6 = pd.DataFrame({s: frames[s]["close"].pct_change(6) for s in SYMBOLS})
    returns12 = pd.DataFrame({s: frames[s]["close"].pct_change(12) for s in SYMBOLS})
    # The frame indexes are aligned by _load_frames; median is contemporaneous
    # and uses only already-closed bars.
    for symbol in SYMBOLS:
        f = frames[symbol]
        peers = [s for s in SYMBOLS if s != symbol]
        peer6 = returns6[peers].median(axis=1, skipna=True)
        peer12 = returns12[peers].median(axis=1, skipna=True)
        f["peer_basket_return_6"] = peer6.reindex(f.index)
        f["peer_basket_return_12"] = peer12.reindex(f.index)
        f["relative_strength_6"] = returns6[symbol].reindex(f.index) - f["peer_basket_return_6"]
        f["relative_strength_12"] = returns12[symbol].reindex(f.index) - f["peer_basket_return_12"]
        f["peer_breadth_6"] = (returns6[peers] > 0.0).sum(axis=1).reindex(f.index)
        f["peer_breadth_12"] = (returns12[peers] > 0.0).sum(axis=1).reindex(f.index)


def _scope_frames(scope_days: int) -> tuple[dict[str, pd.DataFrame], pd.Timestamp, pd.Timestamp]:
    frames = _load_frames(
        SYMBOLS,
        "data/historical",
        "data/microstructure",
        "data/futures_context",
        allow_derived_oi=True,
    )
    for symbol in SYMBOLS:
        frames[symbol] = _prepare(frames[symbol])
        # _prepare exposes the 48-bar balance boundary.  The ignition family
        # deliberately uses a shorter, causal 24-bar balance boundary.
        frames[symbol]["high24_prev"] = frames[symbol]["high"].shift(1).rolling(24, min_periods=24).max()
    _add_cross_asset_features(frames)
    end = min(f.index.max() for f in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    for f in frames.values():
        table = f.attrs["_contract_regime_table"].copy()
        table.loc[table.index < start, "regime_id"] = "OUT_OF_SCOPE"
        f.attrs["_contract_regime_table"] = table
    return frames, start, end


def _edge(condition: pd.Series, start: pd.Timestamp) -> pd.Series:
    value = condition.fillna(False).astype(bool)
    return (value & ~value.shift(1).fillna(False) & (value.index >= start)).astype(bool)


def _signals(frame: pd.DataFrame, family: str, window: int, start: pd.Timestamp) -> pd.Series:
    age = frame["transition_age"]
    in_window = age.between(6, int(window))
    if family == "breadth_ignition":
        # A cross-asset hand-off: peers are already positive, while the local
        # coin crosses from lagging/flat relative strength into leadership.
        condition = (
            in_window
            & (frame["peer_breadth_6"] >= 2)
            & (frame["peer_basket_return_6"] > 0.0)
            & (frame["relative_strength_6"] > 0.0)
            & (frame["relative_strength_6"] > frame["relative_strength_6"].shift(1))
            & (frame["close"] > frame["ema24"])
            & (frame["close_location"] >= 0.55)
            & (frame["flow_delta"] >= 0.0)
        )
    elif family == "vwap_reacceleration":
        # Price accepts the rolling value area after a failed test and begins
        # accelerating; this is a value-acceptance mechanism, not a breakout
        # or short-cover condition.
        condition = (
            in_window
            & (frame["close"].shift(1) <= frame["vwap24"].shift(1))
            & (frame["close"] > frame["vwap24"])
            & (frame["vwap24_slope"] > 0.0)
            & (frame["ret6"] > 0.0)
            & (frame["close_location"] >= 0.55)
            & (frame["flow_delta"] >= 0.0)
            & (frame["peer_basket_return_6"] >= 0.0)
        )
    elif family == "compression_ignition":
        # A previously compressed transition expands above the short balance
        # with broad participation.  The 1.10 compression bound is fixed in
        # advance to avoid mining a single quantile.
        condition = (
            in_window
            & (frame["compression_ratio96"].shift(1) <= 1.10)
            & (frame["range_ratio"] >= 1.05)
            & (frame["rvol20"] >= 1.0)
            & (frame["close"] > frame["high24_prev"])
            & (frame["close_location"] >= 0.60)
            & (frame["peer_breadth_6"] >= 2)
            & (frame["flow_delta"] >= 0.0)
        )
    else:
        raise ValueError(f"unknown family: {family}")
    return _edge(condition, start)


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_transition_ignition_h{horizon}_v1",
        timeframe="1h",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=40.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def run(scope_days: int = 730, random_runs: int = 30) -> dict[str, Any]:
    frames, start, end = _scope_frames(scope_days)
    holdout_days = max(1, int(round(scope_days * 0.30)))
    data_snapshot = canonical_hash({s: {"rows": len(f), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: "aggtrade_oi_funding_1h" for s in SYMBOLS})
    results: list[dict[str, Any]] = []
    for family in ("breadth_ignition", "vwap_reacceleration", "compression_ignition"):
        for window in ENTRY_WINDOWS:
            for horizon in HORIZONS:
                signals = {s: _signals(frames[s], family, window, start) for s in SYMBOLS}
                spec = ExperimentSpec(
                    experiment_id=f"transition_long_{family}_w{window}_h{horizon}",
                    candidate_id="TRANSITION_LONG_IGNITION_VALIDATION",
                    candidate_version=REPORT_VERSION,
                    sleeve="transition_long_research",
                    side="LONG",
                    timeframe="1h",
                    regime_id=REGIME,
                    symbols=SYMBOLS,
                    execution_profile=_profile(horizon),
                    exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                    data_snapshot_id=data_snapshot,
                    context_snapshot_id=context_snapshot,
                    holdout_days=holdout_days,
                    random_runs=max(10, int(random_runs)),
                    random_seed=20260902,
                    latency_grid=(0, 1, 2, 4),
                )
                result = evaluate_experiment(frames, signals, spec)
                result["mechanism_research"] = {
                    "mechanism": family,
                    "params": {"transition_age_window": window, "horizon_bars": horizon},
                    "regime": REGIME,
                    "scope_days": int(scope_days),
                    "selection": "pre-declared independent mechanism families; no holdout selection",
                }
                results.append(result)
                full = result.get("pooled", {}).get("full", {})
                hold = result.get("pooled", {}).get("holdout", {})
                print(
                    family,
                    "w", window,
                    "h", horizon,
                    "status", result.get("status"),
                    "n", full.get("trade_count"),
                    "net", round(float(full.get("net_return_bps") or 0.0), 1),
                    "pf", full.get("pf"),
                    "hold", round(float(hold.get("net_return_bps") or 0.0), 1),
                    flush=True,
                )
    results.sort(key=lambda r: float(r.get("pooled", {}).get("full", {}).get("net_return_bps") or 0.0), reverse=True)
    report = {
        "schema_version": REPORT_VERSION,
        "report": "TRANSITION_LONG_IGNITION_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "regime": REGIME,
        "side": "LONG_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"scope_days": int(scope_days), "start": start.isoformat(), "end": end.isoformat(), "holdout_days": holdout_days},
        "selection_policy": "pre-declared independent ignition mechanisms; canonical controls; no promotion",
        "grid": {"families": ["breadth_ignition", "vwap_reacceleration", "compression_ignition"], "windows": list(ENTRY_WINDOWS), "horizons": list(HORIZONS)},
        "results": results,
    }
    report["report_hash"] = canonical_hash(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--random-runs", type=int, default=30)
    parser.add_argument("--save", default="analysis/reports/transition_long_ignition_validation_730d_20260902.json")
    args = parser.parse_args()
    path = save_report(run(max(180, int(args.scope_days)), max(10, int(args.random_runs))), args.save)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
