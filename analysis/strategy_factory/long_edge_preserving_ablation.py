# -*- coding: utf-8 -*-
"""Pre-registered LONG context ablations that preserve the frozen setup.

Only one causal context dimension is changed at a time: buyer-flow strength
and upper-range location.  The execution profile, 48-bar horizon, costs and
latency remain identical to the selected LONG baseline.  This is a
research-only artifact and cannot create a candidate or shadow bundle.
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
HORIZON_BARS = 48
ENTRY_LATENCY = 2
REPORT_VERSION = "long_edge_preserving_ablation_v1"


@dataclass(frozen=True)
class Hypothesis:
    name: str
    flow_floor: float = 0.02
    range_floor: float = 0.60
    rvol_floor: float = 1.0


HYPOTHESES = (
    Hypothesis("baseline_flow02_range60"),
    Hypothesis("strong_flow05_range60", flow_floor=0.05),
    Hypothesis("strong_flow05_upper_range85", flow_floor=0.05, range_floor=0.85),
    Hypothesis("flow02_upper_range85", range_floor=0.85),
)


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_long_edge_ablation_v1",
        timeframe="1h",
        horizon_bars=HORIZON_BARS,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=ENTRY_LATENCY,
    )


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
    slope = frame["ema24"] / frame["ema24"].shift(12) - 1.0
    return (
        (frame["range_position48"] >= hypothesis.range_floor)
        & (frame["return24"] >= 0.0)
        & (frame["close"] > frame["ema24"])
        & (frame["flow_delta"] >= hypothesis.flow_floor)
        & (frame["rvol20"] >= hypothesis.rvol_floor)
        & (frame["peer_basket_return_24"] >= 0.0)
        & (slope >= 0.005)
    ).fillna(False).astype(bool)


def run(*, scope_days: int = 180, random_runs: int = 100) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    _scope_frames(frames, scope_start)
    data_snapshot = canonical_hash({symbol: _snapshot(frames[symbol]) for symbol in SYMBOLS})
    context_snapshot = canonical_hash({symbol: "aggtrade_1h" for symbol in SYMBOLS})
    results: list[dict[str, Any]] = []
    for hypothesis in HYPOTHESES:
        signals = {symbol: _signals(frames[symbol], hypothesis) for symbol in SYMBOLS}
        spec = ExperimentSpec(
            experiment_id=f"{hypothesis.name}_h48_lat2_{scope_days}d",
            candidate_id="ALL_CONTEXT_UPSIDE_ACCEPTANCE_LONG",
            candidate_version=REPORT_VERSION,
            sleeve="regime_long_research",
            side="LONG",
            timeframe="1h",
            regime_id=REGIME,
            symbols=SYMBOLS,
            execution_profile=_profile(),
            exit_spec=ExitSpec("fixed_48", HORIZON_BARS),
            data_snapshot_id=data_snapshot,
            context_snapshot_id=context_snapshot,
            base_latency_bars=ENTRY_LATENCY,
            latency_grid=(0, 1, 2, 4),
            holdout_days=max(1, int(round(scope_days * 0.30))),
            random_runs=max(10, int(random_runs)),
        )
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {
            "family": hypothesis.name,
            "mechanism": "frozen upside acceptance with one-dimensional buyer-flow/range ablation",
            "params": {"flow_floor": hypothesis.flow_floor, "range_floor": hypothesis.range_floor, "rvol_floor": hypothesis.rvol_floor, "slope_floor": 0.005},
            "selection": "pre_registered_edge_preserving_ablation",
            "target_is_not_acceptance_gate": True,
        }
        results.append(result)
    return {
        "schema_version": REPORT_VERSION,
        "report": "LONG_EDGE_PRESERVING_ABLATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "regime": REGIME, "holdout_days": max(1, int(round(scope_days * 0.30)))},
        "execution_contract": {"profile_id": _profile().profile_id, "entry_latency_bars": ENTRY_LATENCY, "horizon_bars": HORIZON_BARS, "base_and_stress_separate": True, "raw_alpha_is_unlevered": True},
        "hypotheses": [hypothesis.__dict__ for hypothesis in HYPOTHESES],
        "results": results,
        "report_hash": canonical_hash({"results": results, "scope_end": scope_end.isoformat()}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=180)
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--save", default="analysis/reports/long_edge_preserving_ablation_180d_20260827.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])}")
    for result in report["results"]:
        pooled = result["pooled"]
        full = pooled["full"]
        print(f"{result['mechanism_research']['family']} | n={full['trade_count']} net={full['net_return_bps']:.1f} pf={full['pf'] or 0:.3f} recent={pooled['recent_120d']['net_return_bps']:.1f} holdout={pooled['holdout']['net_return_bps']:.1f} stress={pooled['stress']['net_return_bps']:.1f} status={result['status']}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
