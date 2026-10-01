# -*- coding: utf-8 -*-
"""Research-only all-context upside-acceptance LONG latency study.

The signal is a closed-candle momentum/flow setup.  Unlike the legacy state
entry, the selected execution latency is explicit in the profile and is
tested as a first-class mechanism parameter.  This file only writes a
lineage-rich research report.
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
REPORT_VERSION = "all_context_upside_latency_long_research_v1"
EXIT_GRID = (
    ExitSpec("fixed_48", 48),
    ExitSpec("fixed_72", 72),
    ExitSpec("fixed_96", 96),
    ExitSpec("fixed_120", 120),
    ExitSpec("protected_2atr_1r_48", 48, stop_atr_mult=2.0, target_rr=1.0),
    ExitSpec("protected_2atr_2r_48", 48, stop_atr_mult=2.0, target_rr=2.0),
    ExitSpec("protected_2atr_3r_48", 48, stop_atr_mult=2.0, target_rr=3.0),
    ExitSpec("protected_3atr_2r_48", 48, stop_atr_mult=3.0, target_rr=2.0),
    ExitSpec("retrace_30pct_48", 48, retrace_fraction=0.30),
    ExitSpec("retrace_50pct_48", 48, retrace_fraction=0.50),
    ExitSpec("retrace_70pct_48", 48, retrace_fraction=0.70),
)


@dataclass(frozen=True)
class Hypothesis:
    family: str
    range_position_floor: float = 0.60
    flow_floor: float = 0.02
    peer_floor: float = 0.00
    slope_floor: float | None = None
    latency_bars: int = 0


def _profile(exit_spec: ExitSpec, latency_bars: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_10x_all_context_upside_latency{latency_bars}_v1",
        timeframe="1h",
        horizon_bars=exit_spec.horizon_bars,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=latency_bars,
    )


def _hypotheses() -> tuple[Hypothesis, ...]:
    return tuple(
        Hypothesis(
            family=f"all_context_upside_{name}_lat{latency}",
            slope_floor=slope if slope > 0 else None,
            latency_bars=latency,
        )
        for name, slope in (("baseline", 0.0), ("slope02", 0.002), ("slope05", 0.005))
        for latency in (0, 1, 2, 4)
    )


def _scope_frames(frames: dict[str, pd.DataFrame], scope_start: pd.Timestamp) -> None:
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        table.loc[table.index >= scope_start, "regime_id"] = REGIME
        frame.attrs["_contract_regime_table"] = table


def _snapshot(frame: pd.DataFrame) -> str:
    return hashlib.sha256(
        pd.util.hash_pandas_object(frame[["open", "high", "low", "close", "volume"]], index=True)
        .to_numpy()
        .tobytes()
    ).hexdigest()


def _signals(frame: pd.DataFrame, hypothesis: Hypothesis) -> pd.Series:
    slope = frame["ema24"] / frame["ema24"].shift(12) - 1.0
    slope_filter = True if hypothesis.slope_floor is None else slope >= hypothesis.slope_floor
    return (
        (frame["range_position48"] >= hypothesis.range_position_floor)
        & (frame["return24"] >= 0.0)
        & (frame["close"] > frame["ema24"])
        & (frame["flow_delta"] >= hypothesis.flow_floor)
        & (frame["rvol20"] >= 1.0)
        & (frame["peer_basket_return_24"] >= hypothesis.peer_floor)
        & slope_filter
    ).fillna(False).astype(bool)


def run(
    *,
    scope_days: int = 730,
    random_runs: int = 250,
    family_names: tuple[str, ...] | None = None,
    exit_names: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    _scope_frames(frames, scope_start)
    data_snapshot = canonical_hash({symbol: _snapshot(frames[symbol]) for symbol in SYMBOLS})
    context_snapshot = canonical_hash({symbol: "aggtrade_1h" for symbol in SYMBOLS})
    results: list[dict[str, Any]] = []
    hypotheses = tuple(
        item for item in _hypotheses()
        if not family_names or item.family in set(family_names)
    )
    exits = tuple(
        item for item in EXIT_GRID
        if not exit_names or item.name in set(exit_names)
    )
    for hypothesis in hypotheses:
        signals = {symbol: _signals(frames[symbol], hypothesis) for symbol in SYMBOLS}
        for exit_spec in exits:
            profile = _profile(exit_spec, hypothesis.latency_bars)
            spec = ExperimentSpec(
                experiment_id=f"{hypothesis.family}_{exit_spec.name}",
                candidate_id="ALL_CONTEXT_UPSIDE_ACCEPTANCE_LONG",
                candidate_version=REPORT_VERSION,
                sleeve="regime_long_research",
                side="LONG",
                timeframe="1h",
                regime_id=REGIME,
                symbols=SYMBOLS,
                execution_profile=profile,
                exit_spec=exit_spec,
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
                "mechanism": "upper-half positive-drift acceptance with positive flow and explicit delayed execution",
                "params": {
                    "range_position_floor": hypothesis.range_position_floor,
                    "flow_floor": hypothesis.flow_floor,
                    "peer_floor": hypothesis.peer_floor,
                    "slope_floor": hypothesis.slope_floor,
                    "entry_latency_bars": hypothesis.latency_bars,
                },
                "selection": "pre_registered_latency_and_slope_grid",
                "target_net_return_bps": 20000.0,
                "target_is_not_acceptance_gate": True,
            }
            results.append(result)
    return {
        "schema_version": REPORT_VERSION,
        "report": "ALL_CONTEXT_UPSIDE_LATENCY_LONG_RESEARCH",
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
    parser.add_argument("--random-runs", type=int, default=250)
    parser.add_argument("--family", action="append", dest="family_names")
    parser.add_argument("--exit", action="append", dest="exit_names")
    parser.add_argument("--save", default="analysis/reports/all_context_upside_latency_long_research_v1.json")
    args = parser.parse_args()
    report = run(
        scope_days=max(60, int(args.scope_days)),
        random_runs=max(10, int(args.random_runs)),
        family_names=tuple(args.family_names) if args.family_names else None,
        exit_names=tuple(args.exit_names) if args.exit_names else None,
    )
    path = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
