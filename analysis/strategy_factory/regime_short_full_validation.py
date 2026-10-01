# -*- coding: utf-8 -*-
"""Research-only 10x full validation for regime-scoped SHORT mechanisms.

This adapter promotes no strategy.  It takes only the pre-registered
hypotheses from ``regime_mechanism_search`` and evaluates them on the
contract-native non-overlapping engine.  The classifier labels are preserved;
bars outside the selected regime are explicitly ``OUT_OF_SCOPE``.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _hypotheses, _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExitSpec,
    REGIME_SPECS,
    ExperimentSpec,
    evaluate_experiment,
    save_report,
)


SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
REPORT_VERSION = "regime_short_full_validation_v1"


EXIT_GRID = (
    ExitSpec("fixed_4", 4),
    ExitSpec("fixed_8", 8),
    ExitSpec("fixed_12", 12),
    ExitSpec("fixed_16", 16),
    ExitSpec("fixed_24", 24),
    ExitSpec("fixed_48", 48),
    ExitSpec("protected_1p5atr_1r_8", 8, stop_atr_mult=1.5, target_rr=1.0),
    ExitSpec("protected_2atr_1r_12", 12, stop_atr_mult=2.0, target_rr=1.0),
    ExitSpec(
        "trail_2atr_1p5r_24",
        24,
        stop_atr_mult=2.0,
        target_rr=1.5,
        break_even_rr=1.0,
        trailing_activation_rr=1.0,
        trailing_atr_mult=1.5,
    ),
)


def _profile(exit_spec: ExitSpec) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_regime_short_v1",
        timeframe="1h",
        horizon_bars=exit_spec.horizon_bars,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def _scope_frames(frames: dict[str, pd.DataFrame], scope_start: pd.Timestamp) -> None:
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        frame.attrs["_contract_regime_table"] = table


def _snapshot(frame: pd.DataFrame) -> str:
    value = pd.util.hash_pandas_object(
        frame[["open", "high", "low", "close", "volume"]], index=True
    ).to_numpy()
    return hashlib.sha256(value.tobytes()).hexdigest()


def run(
    *,
    symbols: tuple[str, ...] = SYMBOLS,
    scope_days: int = SCOPE_DAYS,
    regimes: tuple[str, ...] | None = None,
    families: tuple[str, ...] | None = None,
    random_runs: int = 250,
    exit_names: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    selected_regimes = tuple(regimes or REGIME_SPECS.keys())
    invalid = [item for item in selected_regimes if item not in REGIME_SPECS]
    if invalid:
        raise ValueError(f"unknown regime(s): {invalid}")
    frames = _load_frames(
        symbols,
        "data/historical",
        "data/microstructure",
        "data/futures_context",
        allow_derived_oi=True,
    )
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    _scope_frames(frames, scope_start)
    requested_families = set(families or ())
    requested_exits = set(exit_names or ())
    exits = tuple(item for item in EXIT_GRID if not requested_exits or item.name in requested_exits)
    if not exits:
        raise ValueError("no exit specifications matched the selection")
    hypotheses = [
        item
        for item in _hypotheses()
        if item.side == "SHORT"
        and item.regime in selected_regimes
        and (not requested_families or item.family in requested_families)
    ]
    if not hypotheses:
        raise ValueError("no pre-registered SHORT hypotheses matched the selection")
    context_snapshot = canonical_hash(
        {
            symbol: {
                "oi_source": frames[symbol].attrs.get("oi_source", "unknown"),
                "required_context": ["ohlcv", "aggtrade_large_flow", "oi", "funding"],
            }
            for symbol in symbols
        }
    )

    results: list[dict[str, Any]] = []
    for hypothesis in hypotheses:
        for exit_spec in exits:
            profile = _profile(exit_spec)
            spec = ExperimentSpec(
                experiment_id=f"regime_short_{hypothesis.hypothesis_id}_{exit_spec.name}",
                candidate_id=f"REGIME_SHORT_{hypothesis.family.upper()}",
                candidate_version=REPORT_VERSION,
                sleeve="regime_short_research",
                side="SHORT",
                timeframe="1h",
                regime_id=hypothesis.regime,
                symbols=symbols,
                execution_profile=profile,
                exit_spec=exit_spec,
                data_snapshot_id=canonical_hash({s: _snapshot(frames[s]) for s in symbols}),
                context_snapshot_id=context_snapshot,
                holdout_days=max(1, int(round(scope_days * 0.30))),
                random_runs=max(10, int(random_runs)),
            )
            signals = {
                symbol: hypothesis.signal_fn(frames[symbol]).fillna(False).astype(bool)
                for symbol in symbols
            }
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {
                "family": hypothesis.family,
                "hypothesis_id": hypothesis.hypothesis_id,
                "regime": hypothesis.regime,
                "mechanism": hypothesis.mechanism,
                "params": hypothesis.params,
                "selection": "pre_registered_regime_scoped_short_full_validation",
                "target_net_return_bps": 20000.0,
                "target_is_not_acceptance_gate": True,
            }
            results.append(result)

    return {
        "schema_version": REPORT_VERSION,
        "report": "REGIME_SHORT_FULL_VALIDATION",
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
            "regimes": list(selected_regimes),
            "families": sorted(requested_families) if requested_families else [item.family for item in hypotheses],
            "exits": [item.name for item in exits],
            "classifier_labels_preserved": True,
        },
        "execution_contract": {
            "profile_family": "closed_candle_next_open_10x_regime_short_v1",
            "non_overlapping_policy": "first_signal_wins_per_symbol",
            "base_and_stress_separate": True,
            "raw_alpha_is_unlevered": True,
        },
        "context_coverage": {
            symbol: {
                "bars": int((frames[symbol].index >= scope_start).sum()),
                "oi_non_null": int(frames[symbol].loc[frames[symbol].index >= scope_start, "open_interest"].notna().sum()),
                "funding_non_null": int(frames[symbol].loc[frames[symbol].index >= scope_start, "funding_rate"].notna().sum()),
                "oi_source": frames[symbol].attrs.get("oi_source", "unknown"),
            }
            for symbol in symbols
        },
        "hypotheses": [
            {
                "family": item.family,
                "hypothesis_id": item.hypothesis_id,
                "regime": item.regime,
                "mechanism": item.mechanism,
                "params": item.params,
            }
            for item in hypotheses
        ],
        "results": results,
        "report_hash": canonical_hash({"results": results, "scope_end": scope_end.isoformat()}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(SYMBOLS))
    parser.add_argument("--regime", action="append", choices=sorted(REGIME_SPECS), dest="regimes")
    parser.add_argument("--family", action="append", dest="families")
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=250)
    parser.add_argument("--exit", action="append", dest="exit_names")
    parser.add_argument("--save", default="analysis/reports/regime_short_full_validation_v1.json")
    args = parser.parse_args()
    report = run(
        symbols=tuple(str(item).upper() for item in args.symbols),
        scope_days=max(60, int(args.scope_days)),
        regimes=tuple(args.regimes) if args.regimes else None,
        families=tuple(args.families) if args.families else None,
        random_runs=max(10, int(args.random_runs)),
        exit_names=tuple(args.exit_names) if args.exit_names else None,
    )
    path = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
