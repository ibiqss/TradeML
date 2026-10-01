# -*- coding: utf-8 -*-
"""Research-only probe for repeatable state-entry Transition LONG events.

The episode screen intentionally allows one entry per transition episode.  This
probe tests the narrower alternative: a causal state-entry (False -> True)
event may re-arm after its condition genuinely turns off, while the canonical
non-overlap horizon still prevents concurrent positions.  It is not a
candidate generator or shadow/bundle writer.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402
from tools.transition_episode_long_search import _load_frames, _prepare, SYMBOLS  # noqa: E402


REPORT_VERSION = "transition_long_state_entry_probe_v1"
REGIME = "TRANSITION"
MECHANISMS = ("breakout_sponsored_relaxed", "breakout_acceptance", "ema_reacceleration", "onset_bull")
HORIZONS = (576, 720, 960, 1200, 1440)


def _condition(frame: pd.DataFrame, name: str) -> pd.Series:
    if name == "breakout_sponsored_relaxed":
        return (
            (frame["close"] > frame["high48_prev"])
            & (frame["close_location"] >= 0.55)
            & (frame["range_ratio"] >= 1.10)
            & (frame["rvol20"] >= 1.0)
            & (frame["flow_delta"] >= 0.0)
            & (frame["oi_pct_6"] >= -0.01)
            & (frame["peer_basket_return_24"] >= 0.0)
        )
    if name == "breakout_acceptance":
        return frame["breakout_acceptance"]
    if name == "ema_reacceleration":
        return frame["ema_reaccel"] & frame["bull"]
    if name == "onset_bull":
        return frame["bull"]
    raise ValueError(name)


def _signals(frame: pd.DataFrame, name: str, start: pd.Timestamp) -> pd.Series:
    condition = _condition(frame, name).fillna(False).astype(bool)
    return (condition & ~condition.shift(1).fillna(False) & (frame.index >= start)).astype(bool)


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_transition_state_entry_h{horizon}_v1",
        timeframe="1h",
        horizon_bars=horizon,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=40.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def run(scope_days: int = 1800, random_runs: int = 50) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    for symbol in SYMBOLS:
        frames[symbol] = _prepare(frames[symbol])
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=scope_days)
    holdout_days = max(1, int(round(scope_days * 0.30)))
    snapshot = canonical_hash({s: {"rows": len(f), "end": f.index.max().isoformat()} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    for name in MECHANISMS:
        signals = {s: _signals(frames[s], name, start) for s in SYMBOLS}
        for horizon in HORIZONS:
            spec = ExperimentSpec(
                experiment_id=f"transition_state_entry_{name}_h{horizon}",
                candidate_id="TRANSITION_STATE_ENTRY_PROBE",
                candidate_version=REPORT_VERSION,
                sleeve="transition_long_research",
                side="LONG",
                timeframe="1h",
                regime_id=REGIME,
                symbols=SYMBOLS,
                execution_profile=_profile(horizon),
                exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                data_snapshot_id=snapshot,
                context_snapshot_id=canonical_hash({s: "aggtrade_oi_funding_1h" for s in SYMBOLS}),
                holdout_days=holdout_days,
                random_runs=max(10, random_runs),
                random_seed=20260902,
                latency_grid=(0, 1, 2, 4),
            )
            result = evaluate_experiment(frames, signals, spec)
            result["research_mechanism"] = {"mechanism": name, "event_policy": "condition state-entry, then canonical non-overlap", "horizon_bars": horizon, "scope_days": scope_days}
            results.append(result)
            p = result.get("pooled", {}).get("full", {})
            h = result.get("pooled", {}).get("holdout", {})
            print(name, "h", horizon, "status", result.get("status"), "n", p.get("trade_count"), "net", round(float(p.get("net_return_bps") or 0), 1), "pf", p.get("pf"), "hold", round(float(h.get("net_return_bps") or 0), 1), "recent", round(float(result.get("pooled", {}).get("recent_120d", {}).get("net_return_bps") or 0), 1), flush=True)
    report = {
        "schema_version": REPORT_VERSION,
        "report": "TRANSITION_LONG_STATE_ENTRY_PROBE",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "regime": REGIME,
        "side": "LONG_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"scope_days": scope_days, "start": start.isoformat(), "holdout_days": holdout_days, "end": end.isoformat()},
        "selection_policy": "pre-declared mechanisms/horizons; no holdout selection; no promotion",
        "results": results,
    }
    report["report_hash"] = canonical_hash(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=1800)
    parser.add_argument("--random-runs", type=int, default=50)
    parser.add_argument("--save", default="analysis/reports/transition_long_state_entry_probe_1800d_20260902.json")
    args = parser.parse_args()
    path = save_report(run(max(180, args.scope_days), max(10, args.random_runs)), args.save)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
