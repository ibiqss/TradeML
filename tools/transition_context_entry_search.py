# -*- coding: utf-8 -*-
"""Search direct, causal context-transition entries for TRANSITION LONG.

Unlike the broad 5m screen, this experiment asks whether the *first* closed
1h bar that establishes a directional context inside TRANSITION is itself a
usable event.  It is research-only and never writes a candidate or runtime
configuration.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.research_experiment import (
    ENGINE_ID,
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
)


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (24, 48, 72, 96, 120, 192)


def _state_entry(condition: pd.Series, cooldown: int = 24) -> pd.Series:
    value = condition.fillna(False).astype(bool)
    recent = value.shift(1).rolling(cooldown, min_periods=1).max().fillna(False)
    return value & ~recent.astype(bool)


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame.copy()
    f["regime_id"] = f.attrs["_contract_regime_table"]["regime_id"].reindex(f.index)
    f["ret24_ctx"] = f["close"].pct_change(24)
    f["ema_gap_ctx"] = f["ema24"] / f["ema96"] - 1.0
    f["bull_core"] = (
        f["regime_id"].eq("TRANSITION")
        & (f["ret24_ctx"] > 0.0)
        & (f["ema_gap_ctx"] > 0.0)
        & (f["peer_basket_return_24"] > 0.0)
        & (f["relative_strength_24"] > 0.0)
    )
    f["bear_core"] = (
        f["regime_id"].eq("TRANSITION")
        & (f["ret24_ctx"] < 0.0)
        & (f["ema_gap_ctx"] < 0.0)
        & (f["peer_basket_return_24"] < 0.0)
        & (f["relative_strength_24"] < 0.0)
    )
    # State transitions are evaluated only at the closed candle.  A signal
    # may therefore be entered at the next 1h open without future leakage.
    return f


def _hypotheses(frames: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    return [
        {
            "id": "bull_context_first_acceptance",
            "mechanism": "Transition enters a supported bullish state: positive 24h slope, EMA alignment, peer support and relative leadership.",
            "signal": lambda f: _state_entry(f["bull_core"]),
        },
        {
            "id": "bull_context_flow_confirmation",
            "mechanism": "Bullish Transition state plus positive closed-candle flow impact.",
            "signal": lambda f: _state_entry(f["bull_core"] & (f["flow_delta"] > 0.0)),
        },
        {
            "id": "bull_context_oi_confirmation",
            "mechanism": "Bullish Transition state plus non-declining open interest.",
            "signal": lambda f: _state_entry(f["bull_core"] & (f["oi_pct_6"] > 0.0)),
        },
        {
            "id": "bull_context_compression_release",
            "mechanism": "Bullish Transition state with volatility recovering from a prior compressed state.",
            "signal": lambda f: _state_entry(f["bull_core"] & (f["compression_ratio96"] > 1.0) & (f["compression_ratio96"].shift(1) <= 1.0)),
        },
        {
            "id": "bull_context_range_acceptance",
            "mechanism": "Bullish Transition state accepts the prior 48h upper range with constructive flow.",
            "signal": lambda f: _state_entry(f["bull_core"] & (f["close"] > f["high48_prev"]) & (f["flow_delta"] > 0.0)),
        },
        {
            "id": "bull_context_leader_flip",
            "mechanism": "Transition relative strength flips from non-leader to leader while the peer basket is positive.",
            "signal": lambda f: _state_entry(
                f["regime_id"].eq("TRANSITION")
                & (f["relative_strength_24"] > 0.0)
                & (f["relative_strength_24"].shift(1) <= 0.0)
                & (f["peer_basket_return_24"] > 0.0)
                & (f["ret24_ctx"] > 0.0)
            ),
        },
        {
            "id": "transition_oi_flush_reversal",
            "mechanism": "Transition downside extension with OI contraction and negative flow is reclaimed before a long entry.",
            "signal": lambda f: _state_entry(
                f["regime_id"].eq("TRANSITION")
                & (f["ret24_ctx"] < -0.01)
                & (f["oi_pct_6"] < -0.01)
                & (f["flow_delta"] <= 0.0)
                & (f["close"] > f["low48_prev"])
            ),
        },
        {
            "id": "transition_seller_exhaustion_reclaim",
            "mechanism": "Transition lower-range sweep is rejected while flow stops deteriorating.",
            "signal": lambda f: _state_entry(
                f["regime_id"].eq("TRANSITION")
                & (f["low"] < f["low48_prev"])
                & (f["close"] > f["low48_prev"])
                & (f["close_location"] >= 0.60)
                & (f["flow_delta"] >= f["flow_delta"].rolling(12, min_periods=6).median())
            ),
        },
    ]


def run(*, scope_days: int = 730, data_dir: str | Path = "data/historical", micro_dir: str | Path = "data/microstructure", context_dir: str | Path = "data/futures_context") -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, data_dir, micro_dir, context_dir, allow_derived_oi=True)
    latest = min(frame.index.max() for frame in frames.values())
    scope_start = latest - pd.Timedelta(days=scope_days)
    frames = {s: _features(f.loc[f.index >= scope_start].copy()) for s, f in frames.items()}
    # Keep the cached regime table aligned after slicing.
    for frame in frames.values():
        frame.attrs["_contract_regime_table"] = frame.attrs.get("_contract_regime_table", pd.DataFrame()).reindex(frame.index)
    results: list[dict[str, Any]] = []
    for hyp in _hypotheses(frames):
        for horizon in HORIZONS:
            profile = ExecutionProfile(
                profile_id=f"transition_context_1h_h{horizon}_v1",
                timeframe="1h",
                horizon_bars=horizon,
                fee_bps_per_side=5.0,
                slippage_bps_per_side=5.0,
                required_context=("ohlcv",),
                entry_latency_bars=0,
            )
            spec = ExperimentSpec(
                experiment_id=f"transition_context_{hyp['id']}_h{horizon}",
                candidate_id=f"transition_context_{hyp['id']}",
                candidate_version="v1",
                sleeve="TRANSITION_LONG",
                side="LONG",
                timeframe="1h",
                regime_id="TRANSITION",
                symbols=SYMBOLS,
                execution_profile=profile,
                exit_spec=ExitSpec(name=f"fixed_{horizon}", horizon_bars=horizon),
                data_snapshot_id="historical_730d_common_window",
                context_snapshot_id="historical_context_730d",
                base_latency_bars=0,
                latency_grid=(0, 1, 2, 4),
                recent_days=120,
                holdout_days=54,
                random_runs=300,
            )
            signals = {s: hyp["signal"](f).fillna(False).astype(bool) for s, f in frames.items()}
            report = evaluate_experiment(frames, signals, spec)
            pooled = report.get("pooled", {})
            results.append({
                "hypothesis_id": hyp["id"],
                "mechanism": hyp["mechanism"],
                "horizon_bars": horizon,
                "status": report.get("status"),
                "pooled": pooled,
                "recent_120d": report.get("recent", {}),
                "holdout": report.get("holdout", {}),
                "stress": report.get("stress", {}),
                "controls": report.get("controls", {}),
                "per_symbol": report.get("per_symbol", {}),
                "signal_counts": {s: int(signals[s].sum()) for s in SYMBOLS},
            })
    return {
        "schema_version": "transition_context_entry_search_v1",
        "report": "TRANSITION_LONG_CONTEXT_ENTRY_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "symbols": list(SYMBOLS),
        "regime": "TRANSITION",
        "scope": {"scope_days": scope_days, "scope_start": scope_start.isoformat(), "scope_end": latest.isoformat()},
        "execution_contract": {"signal": "closed 1h context-state transition", "entry": "next 1h open", "cost": "5 bps fee + 5 bps slippage per side", "horizons": list(HORIZONS)},
        "selection_policy": "predeclared context mechanisms; no post-result threshold changes; no promotion",
        "results": results,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope-days", type=int, default=730)
    p.add_argument("--data-dir", default="data/historical")
    p.add_argument("--micro-dir", default="data/microstructure")
    p.add_argument("--context-dir", default="data/futures_context")
    p.add_argument("--save", default="analysis/reports/transition_context_entry_search_730d_20260902.json")
    args = p.parse_args()
    report = run(scope_days=max(180, args.scope_days), data_dir=args.data_dir, micro_dir=args.micro_dir, context_dir=args.context_dir)
    target = Path(args.save)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"saved": str(target), "results": len(report["results"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
