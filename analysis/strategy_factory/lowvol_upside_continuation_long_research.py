# -*- coding: utf-8 -*-
"""Research-only LONG mechanism for upside continuation inside SIDEWAYS_LOWVOL.

This experiment separates the mechanism from the older state-entry probe.  A
closed candle can remain eligible while the low-vol regime persists; the
execution contract's first-signal-wins filter, not a hidden state reset,
prevents overlapping positions.  The distinction matters because the first
bar of a state was often a premature entry in the previous probe.

The module emits validation evidence only.  It never creates a candidate,
shadow bundle, active strategy or live configuration.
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
REGIME = "SIDEWAYS_LOWVOL"
REPORT_VERSION = "lowvol_upside_continuation_long_research_v1"

EXIT_GRID = (
    ExitSpec("fixed_24", 24),
    ExitSpec("fixed_48", 48),
    ExitSpec("fixed_72", 72),
    ExitSpec("protected_2atr_1r_48", 48, stop_atr_mult=2.0, target_rr=1.0),
)


def _profile(exit_spec: ExitSpec) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_sideways_lowvol_upside_v1",
        timeframe="1h",
        horizon_bars=exit_spec.horizon_bars,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow"),
    )


@dataclass(frozen=True)
class Hypothesis:
    family: str
    range_position_floor: float = 0.60
    flow_floor: float = 0.02
    rvol_floor: float = 1.00
    peer_floor: float = 0.00
    ema_slope_floor: float = 0.00
    return_floor: float = 0.00

    @property
    def mechanism(self) -> str:
        return (
            "In the canonical low-volatility range, upper-half location, "
            "positive drift, flow and breadth identify upside acceptance; "
            "the first eligible closed candle wins and later bars cannot overlap."
        )


def _hypotheses() -> tuple[Hypothesis, ...]:
    # Registered ablations keep the mechanism fixed while testing only causal
    # strength/breadth thresholds.  No result is selected on the target bps.
    return (
        Hypothesis("lowvol_upside_acceptance_baseline"),
        Hypothesis("lowvol_upside_acceptance_slope02", ema_slope_floor=0.002),
        Hypothesis("lowvol_upside_acceptance_slope05", ema_slope_floor=0.005),
        Hypothesis("lowvol_upside_acceptance_effort05", flow_floor=0.05),
        Hypothesis("lowvol_upside_acceptance_peer02", peer_floor=0.002),
        Hypothesis("lowvol_upside_acceptance_pos65", range_position_floor=0.65),
    )


def _scope_frames(frames: dict[str, pd.DataFrame], scope_start: pd.Timestamp) -> dict[str, int]:
    counts: dict[str, int] = {}
    for symbol, frame in frames.items():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        source = table["regime_id"].astype(str)
        in_scope = source.eq(REGIME)
        table["regime_id"] = table["regime_id"].where(in_scope, "OUT_OF_SCOPE")
        frame.attrs["_contract_regime_table"] = table
        counts[symbol] = int(in_scope.sum())
    return counts


def _snapshot(frame: pd.DataFrame) -> str:
    payload = frame[["open", "high", "low", "close", "volume"]]
    return hashlib.sha256(
        pd.util.hash_pandas_object(payload, index=True).to_numpy().tobytes()
    ).hexdigest()


def _signals(frame: pd.DataFrame, hypothesis: Hypothesis) -> pd.Series:
    slope = frame["ema24"] / frame["ema24"].shift(12) - 1.0
    return (
        (frame["range_position48"] >= hypothesis.range_position_floor)
        & (frame["return24"] >= hypothesis.return_floor)
        & (frame["close"] > frame["ema24"])
        & (frame["flow_delta"] >= hypothesis.flow_floor)
        & (frame["rvol20"] >= hypothesis.rvol_floor)
        & (frame["peer_basket_return_24"] >= hypothesis.peer_floor)
        & (slope >= hypothesis.ema_slope_floor)
    ).fillna(False).astype(bool)


def run(
    *,
    symbols: tuple[str, ...] = SYMBOLS,
    scope_days: int = 730,
    random_runs: int = 250,
    exit_names: tuple[str, ...] | None = None,
    family_names: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    frames = _load_frames(
        symbols,
        "data/historical",
        "data/microstructure",
        "data/futures_context",
        allow_derived_oi=True,
    )
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    regime_counts = _scope_frames(frames, scope_start)
    hypotheses = tuple(
        item for item in _hypotheses() if not family_names or item.family in set(family_names)
    )
    exits = tuple(item for item in EXIT_GRID if not exit_names or item.name in set(exit_names))
    data_snapshot = canonical_hash({symbol: _snapshot(frames[symbol]) for symbol in symbols})
    context_snapshot = canonical_hash(
        {symbol: {"flow": "aggtrade_1h", "regime": REGIME} for symbol in symbols}
    )
    results: list[dict[str, Any]] = []
    for hypothesis in hypotheses:
        signals = {symbol: _signals(frames[symbol], hypothesis) for symbol in symbols}
        for exit_spec in exits:
            spec = ExperimentSpec(
                experiment_id=f"lowvol_upside_{hypothesis.family}_{exit_spec.name}",
                candidate_id="SIDEWAYS_LOWVOL_UPSIDE_CONTINUATION_LONG",
                candidate_version=REPORT_VERSION,
                sleeve="regime_long_research",
                side="LONG",
                timeframe="1h",
                regime_id=REGIME,
                symbols=symbols,
                execution_profile=_profile(exit_spec),
                exit_spec=exit_spec,
                data_snapshot_id=data_snapshot,
                context_snapshot_id=context_snapshot,
                holdout_days=max(1, int(round(scope_days * 0.30))),
                random_runs=max(10, int(random_runs)),
            )
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {
                "family": hypothesis.family,
                "regime": REGIME,
                "mechanism": hypothesis.mechanism,
                "params": {
                    "range_position_floor": hypothesis.range_position_floor,
                    "flow_floor": hypothesis.flow_floor,
                    "rvol_floor": hypothesis.rvol_floor,
                    "peer_floor": hypothesis.peer_floor,
                    "ema_slope_floor": hypothesis.ema_slope_floor,
                    "return_floor": hypothesis.return_floor,
                },
                "entry_policy": "first eligible closed candle wins per symbol/horizon",
                "target_net_return_bps": 20000.0,
                "target_is_not_acceptance_gate": True,
            }
            results.append(result)
    return {
        "schema_version": REPORT_VERSION,
        "report": "SIDEWAYS_LOWVOL_UPSIDE_CONTINUATION_LONG_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "symbols": list(symbols),
        "scope": {
            "timeframe": "1h",
            "scope_days": int(scope_days),
            "scope_start": scope_start.isoformat(),
            "scope_end": scope_end.isoformat(),
            "recent_days": 120,
            "holdout_days": max(1, int(round(scope_days * 0.30))),
            "regime": REGIME,
            "regime_policy": "stable canonical SIDEWAYS_LOWVOL only",
            "families": [item.family for item in hypotheses],
            "exits": [item.name for item in exits],
        },
        "execution_contract": {
            "profile_family": "closed_candle_next_open_10x_sideways_lowvol_upside_v1",
            "non_overlapping_policy": "first eligible signal wins per symbol",
            "base_and_stress_separate": True,
            "raw_alpha_is_unlevered": True,
        },
        "regime_counts": regime_counts,
        "hypotheses": [
            {
                "family": item.family,
                "regime": REGIME,
                "mechanism": item.mechanism,
                "params": {
                    "range_position_floor": item.range_position_floor,
                    "flow_floor": item.flow_floor,
                    "rvol_floor": item.rvol_floor,
                    "peer_floor": item.peer_floor,
                    "ema_slope_floor": item.ema_slope_floor,
                    "return_floor": item.return_floor,
                },
            }
            for item in hypotheses
        ],
        "results": results,
        "report_hash": canonical_hash({"results": results, "scope_end": scope_end.isoformat()}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(SYMBOLS))
    parser.add_argument("--exit", action="append", dest="exit_names")
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--random-runs", type=int, default=250)
    parser.add_argument("--family", action="append", dest="family_names")
    parser.add_argument(
        "--save",
        default="analysis/reports/lowvol_upside_continuation_long_research_v1.json",
    )
    args = parser.parse_args()
    report = run(
        symbols=tuple(str(item).upper() for item in args.symbols),
        scope_days=max(60, int(args.scope_days)),
        random_runs=max(10, int(args.random_runs)),
        exit_names=tuple(args.exit_names) if args.exit_names else None,
        family_names=tuple(args.family_names) if args.family_names else None,
    )
    path = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
