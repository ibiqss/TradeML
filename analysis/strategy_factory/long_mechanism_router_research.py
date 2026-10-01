# -*- coding: utf-8 -*-
"""Research mutually exclusive LONG mechanism routes.

The failure autopsy suggests that the LONG setup is not one mechanism.  This
lab keeps the frozen setup and execution contract, then separates signals into
an extreme-impulse continuation route and a non-extreme failed-acceptance
reclaim route.  It is diagnostic/research-only; no candidate or shadow bundle
is produced.
"""

from __future__ import annotations

import argparse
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
REPORT_VERSION = "long_mechanism_router_research_v1"


@dataclass(frozen=True)
class Route:
    name: str
    description: str


ROUTES = (
    Route("baseline_control", "frozen LONG setup; no route condition"),
    Route("impulse_continuation", "base AND (shock_ratio >= 2.5 OR rvol20 >= 2.0)"),
    Route("failed_acceptance_reclaim", "base AND NOT extreme_impulse AND (close_location <= .65 OR upper_wick >= .35)"),
    Route("mechanism_router_union", "base AND (extreme_impulse OR non_extreme_failed_acceptance)"),
)


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_long_router_v1",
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


def _base(frame: pd.DataFrame) -> pd.Series:
    slope = frame["ema24"] / frame["ema24"].shift(12) - 1.0
    return (
        (frame["range_position48"] >= 0.60)
        & (frame["return24"] >= 0.0)
        & (frame["close"] > frame["ema24"])
        & (frame["flow_delta"] >= 0.02)
        & (frame["rvol20"] >= 1.0)
        & (frame["peer_basket_return_24"] >= 0.0)
        & (slope >= 0.005)
    ).fillna(False).astype(bool)


def _routes(frame: pd.DataFrame) -> dict[str, pd.Series]:
    base = _base(frame)
    close_location = pd.to_numeric(frame["close_location"], errors="coerce")
    candle_range = (pd.to_numeric(frame["high"], errors="coerce") - pd.to_numeric(frame["low"], errors="coerce")).replace(0.0, pd.NA)
    upper_wick = (
        pd.to_numeric(frame["high"], errors="coerce")
        - pd.concat([pd.to_numeric(frame["open"], errors="coerce"), pd.to_numeric(frame["close"], errors="coerce")], axis=1).max(axis=1)
    ) / candle_range
    upper_wick = pd.to_numeric(upper_wick, errors="coerce")
    rvol = pd.to_numeric(frame["rvol20"], errors="coerce")
    shock = pd.to_numeric(frame["shock_ratio"], errors="coerce")
    extreme = (shock >= 2.5) | (rvol >= 2.0)
    rejection = (close_location <= 0.65) | (upper_wick >= 0.35)
    return {
        "baseline_control": base,
        "impulse_continuation": (base & extreme).fillna(False).astype(bool),
        "failed_acceptance_reclaim": (base & ~extreme & rejection).fillna(False).astype(bool),
        "mechanism_router_union": (base & (extreme | ((~extreme) & rejection))).fillna(False).astype(bool),
    }


def run(*, scope_days: int = 180, random_runs: int = 100) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    _scope_frames(frames, scope_start)
    data_snapshot = canonical_hash({symbol: str(frame.index.max()) for symbol, frame in frames.items()})
    context_snapshot = canonical_hash({symbol: "aggtrade_1h" for symbol in SYMBOLS})
    routes_by_symbol = {symbol: _routes(frame) for symbol, frame in frames.items()}
    results: list[dict[str, Any]] = []
    for route in ROUTES:
        signals = {symbol: routes_by_symbol[symbol][route.name] for symbol in SYMBOLS}
        spec = ExperimentSpec(
            experiment_id=f"{route.name}_h48_lat2_{scope_days}d",
            candidate_id="LONG_MECHANISM_ROUTER_RESEARCH",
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
            "family": route.name,
            "mechanism": "mutually exclusive impulse continuation vs failed-acceptance reclaim",
            "description": route.description,
            "selection": "pre_registered_from_long_failure_autopsy",
            "target_is_not_acceptance_gate": True,
        }
        results.append(result)
    return {
        "schema_version": REPORT_VERSION,
        "report": "LONG_MECHANISM_ROUTER_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "symbols": list(SYMBOLS),
        "scope": {
            "timeframe": "1h",
            "scope_days": int(scope_days),
            "scope_start": scope_start.isoformat(),
            "scope_end": scope_end.isoformat(),
            "regime": REGIME,
            "holdout_days": max(1, int(round(scope_days * 0.30))),
        },
        "execution_contract": {
            "profile_id": _profile().profile_id,
            "entry_latency_bars": ENTRY_LATENCY,
            "horizon_bars": HORIZON_BARS,
            "base_and_stress_separate": True,
            "raw_alpha_is_unlevered": True,
        },
        "routes": [route.__dict__ for route in ROUTES],
        "results": results,
        "report_hash": canonical_hash({"results": results, "scope_end": scope_end.isoformat()}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=180)
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--save", default="analysis/reports/long_mechanism_router_research_180d_20260827.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    output = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])}")
    for result in report["results"]:
        pooled = result["pooled"]
        full = pooled["full"]
        print(
            f"{result['mechanism_research']['family']} | n={full['trade_count']} net={full['net_return_bps']:.1f} "
            f"pf={full['pf'] or 0:.3f} recent={pooled['recent_120d']['net_return_bps']:.1f} "
            f"holdout={pooled['holdout']['net_return_bps']:.1f} stress={pooled['stress']['net_return_bps']:.1f} status={result['status']}"
        )
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
