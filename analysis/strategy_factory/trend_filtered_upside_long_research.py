# -*- coding: utf-8 -*-
"""Research-only trend-context LONG mechanism refinement.

This experiment keeps the validated upside-acceptance core but adds causal
trend-context filters.  It is deliberately separate from the existing report
so that a stricter trend hypothesis cannot silently overwrite the prior lead.
No candidate, shadow bundle, or live configuration is produced.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
)


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "ALL_CONTEXT"
REPORT_VERSION = "trend_filtered_upside_long_research_v1"


@dataclass(frozen=True)
class Hypothesis:
    family: str
    range_position_floor: float = 0.60
    flow_floor: float = 0.02
    peer_floor: float = 0.0
    slope24_floor: float = 0.005
    slope96_floor: float = 0.0
    efficiency_floor: float = 0.10
    atr_rank_min: float = 0.0
    atr_rank_max: float = 1.0
    return24_max: float | None = None
    latency_bars: int = 2


def _profile(latency_bars: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_10x_trend_filtered_upside_lat{latency_bars}_v1",
        timeframe="1h",
        horizon_bars=48,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=latency_bars,
    )


def _hypotheses() -> tuple[Hypothesis, ...]:
    # Pre-registered causal refinements, intentionally small and interpretable.
    bases = (
        Hypothesis("trend_core", range_position_floor=0.55, flow_floor=0.00, slope24_floor=0.002, slope96_floor=0.000, efficiency_floor=0.10, atr_rank_max=0.95),
        Hypothesis("trend_confirmed", range_position_floor=0.60, flow_floor=0.02, slope24_floor=0.005, slope96_floor=0.001, efficiency_floor=0.10, atr_rank_max=0.95),
        Hypothesis("trend_strict", range_position_floor=0.60, flow_floor=0.02, slope24_floor=0.005, slope96_floor=0.002, efficiency_floor=0.15, atr_rank_max=0.90),
        Hypothesis("trend_flow_strict", range_position_floor=0.60, flow_floor=0.05, slope24_floor=0.005, slope96_floor=0.001, efficiency_floor=0.10, atr_rank_max=0.95),
        Hypothesis("trend_deep", range_position_floor=0.65, flow_floor=0.02, slope24_floor=0.005, slope96_floor=0.001, efficiency_floor=0.10, atr_rank_max=0.95),
        Hypothesis("trend_not_overextended", range_position_floor=0.60, flow_floor=0.02, slope24_floor=0.005, slope96_floor=0.001, efficiency_floor=0.10, atr_rank_max=0.95, return24_max=0.03),
        Hypothesis("trend_compressed", range_position_floor=0.60, flow_floor=0.02, slope24_floor=0.005, slope96_floor=0.001, efficiency_floor=0.10, atr_rank_min=0.10, atr_rank_max=0.85),
    )
    values: list[Hypothesis] = []
    for base in bases:
        for latency in (0, 2, 4):
            values.append(Hypothesis(**{**base.__dict__, "family": f"trend_filtered_{base.family}_lat{latency}", "latency_bars": latency}))
    return tuple(values)


def _scope_frames(frames: dict[str, pd.DataFrame], scope_start: pd.Timestamp) -> None:
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        table.loc[table.index >= scope_start, "regime_id"] = REGIME
        frame.attrs["_contract_regime_table"] = table


def _snapshot(frame: pd.DataFrame) -> str:
    return hashlib.sha256(
        pd.util.hash_pandas_object(frame[["open", "high", "low", "close", "volume"]], index=True).to_numpy().tobytes()
    ).hexdigest()


def _signals(frame: pd.DataFrame, hypothesis: Hypothesis) -> pd.Series:
    slope24 = frame["ema24"] / frame["ema24"].shift(12) - 1.0
    slope96 = frame["ema96"] / frame["ema96"].shift(48) - 1.0
    trend = (
        (frame["close"] > frame["ema96"])
        & (frame["ema24"] > frame["ema96"])
        & (slope24 >= hypothesis.slope24_floor)
        & (slope96 >= hypothesis.slope96_floor)
        & (frame["efficiency_96"] >= hypothesis.efficiency_floor)
        & (frame["atr_rank_240"] >= hypothesis.atr_rank_min)
        & (frame["atr_rank_240"] <= hypothesis.atr_rank_max)
    )
    if hypothesis.return24_max is not None:
        trend &= frame["return24"] <= hypothesis.return24_max
    return (
        trend
        & (frame["range_position48"] >= hypothesis.range_position_floor)
        & (frame["return24"] >= 0.0)
        & (frame["close"] > frame["ema24"])
        & (frame["flow_delta"] >= hypothesis.flow_floor)
        & (frame["rvol20"] >= 1.0)
        & (frame["peer_basket_return_24"] >= hypothesis.peer_floor)
    ).fillna(False).astype(bool)


def run(*, scope_days: int = 730, random_runs: int = 100) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    _scope_frames(frames, scope_start)
    data_snapshot = canonical_hash({symbol: _snapshot(frames[symbol]) for symbol in SYMBOLS})
    context_snapshot = canonical_hash({symbol: "aggtrade_1h" for symbol in SYMBOLS})
    results: list[dict[str, Any]] = []
    for hypothesis in _hypotheses():
        signals = {symbol: _signals(frames[symbol], hypothesis) for symbol in SYMBOLS}
        profile = _profile(hypothesis.latency_bars)
        spec = ExperimentSpec(
            experiment_id=f"{hypothesis.family}_fixed48",
            candidate_id="TREND_FILTERED_UPSIDE_LONG",
            candidate_version=REPORT_VERSION,
            sleeve="regime_long_research",
            side="LONG",
            timeframe="1h",
            regime_id=REGIME,
            symbols=SYMBOLS,
            execution_profile=profile,
            exit_spec=ExitSpec("fixed_48", 48),
            data_snapshot_id=data_snapshot,
            context_snapshot_id=context_snapshot,
            base_latency_bars=hypothesis.latency_bars,
            latency_grid=(0, 1, 2, 4),
            holdout_days=max(1, int(round(scope_days * 0.30))),
            random_runs=max(10, int(random_runs)),
        )
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {
            "family": hypothesis.family,
            "mechanism": "upside acceptance gated by causal multi-horizon trend context",
            "params": {k: v for k, v in hypothesis.__dict__.items() if k != "family"},
            "selection": "pre_registered_trend_context_grid",
            "target_net_return_bps": 20000.0,
            "target_is_not_acceptance_gate": True,
        }
        results.append(result)
    return {
        "schema_version": REPORT_VERSION,
        "report": "TREND_FILTERED_UPSIDE_LONG_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": scope_days, "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "regime": REGIME, "holdout_days": max(1, int(round(scope_days * 0.30)))},
        "execution_contract": {"non_overlapping_policy": "first eligible signal wins per symbol/horizon", "base_and_stress_separate": True, "raw_alpha_is_unlevered": True},
        "results": results,
        "report_hash": canonical_hash({"results": results, "scope_end": scope_end.isoformat()}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--save", default="analysis/reports/trend_filtered_upside_long_research_v1.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
