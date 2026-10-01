# -*- coding: utf-8 -*-
"""Research-only regime-scoped upper failed-auction SHORT search.

The event is deliberately decomposed into causal mechanisms rather than a
parameter optimizer:

* failed auction followed by a negative-flow flip;
* failed auction followed by a retest from below; and
* crowded futures positioning that rolls over at the failed auction.

The selected classifier regime is preserved in the frame.  This module never
creates a strategy candidate, shadow bundle, active config or live order.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import Hypothesis, _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    REGIME_SPECS,
    evaluate_experiment,
    save_report,
)
from analysis.strategy_factory.sideways_lowvol_short_mechanism_lab_v4 import _attach_positioning  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
REPORT_VERSION = "upper_failure_regime_short_search_v1"
ALL_CONTEXT = "ALL_CONTEXT"
CANONICAL_REGIMES = frozenset({"SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK", "HIGH_VOL_TREND", "TRANSITION"})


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
        profile_id="closed_candle_next_open_10x_upper_failure_regime_short_v1",
        timeframe="1h",
        horizon_bars=exit_spec.horizon_bars,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def _upper_hypotheses(regime: str) -> list[Hypothesis]:
    out: list[Hypothesis] = []
    for lookback in (20, 48):
        for delay in (1, 2):
            for z_floor in (0.25, 0.75):
                params = {
                    "lookback": float(lookback),
                    "confirmation_delay": float(delay),
                    "z_floor": float(z_floor),
                    "setup_close_location_max": 0.50,
                    "confirm_close_location_max": 0.50,
                    "flow_flip_max": -0.01,
                }

                def signal(frame: pd.DataFrame, *, lb=lookback, d=delay, z=z_floor, p=params) -> pd.Series:
                    upper = frame["high"].rolling(lb, min_periods=lb).max().shift(1)
                    setup = (
                        (frame["high"] > upper)
                        & (frame["close"] < upper)
                        & (frame["close_location"] <= p["setup_close_location_max"])
                        & (frame["z48"] >= z)
                        & (frame["flow_delta"] >= 0.0)
                    )
                    return (
                        setup.shift(d).fillna(False)
                        & (frame["close"] < frame["low"].shift(1))
                        & (frame["close"] <= frame["close"].shift(1))
                        & (frame["close_location"] <= p["confirm_close_location_max"])
                        & (frame["flow_delta"] <= p["flow_flip_max"])
                    )

                out.append(
                    Hypothesis(
                        f"upper_failed_flow_flip_l{lookback}_d{delay}_z{int(z_floor * 100):02d}",
                        "SHORT",
                        regime,
                        "An upper failed auction is entered only after the next closed candle flips to negative flow and a lower close.",
                        params,
                        signal,
                    )
                )

    for lookback in (20, 48):
        for delay in (1, 2, 3):
            params = {
                "lookback": float(lookback),
                "retest_delay": float(delay),
                "setup_z_floor": 0.25,
                "retest_close_location_max": 0.45,
            }

            def signal(frame: pd.DataFrame, *, lb=lookback, d=delay, p=params) -> pd.Series:
                upper = frame["high"].rolling(lb, min_periods=lb).max().shift(1)
                setup = (
                    (frame["high"] > upper)
                    & (frame["close"] < upper)
                    & (frame["close_location"] <= 0.50)
                    & (frame["z48"] >= p["setup_z_floor"])
                )
                level = upper.where(setup).shift(d)
                return (
                    setup.shift(d).fillna(False)
                    & level.notna()
                    & (frame["high"] >= level)
                    & (frame["close"] < level)
                    & (frame["close"] <= frame["close"].shift(1))
                    & (frame["flow_delta"] <= 0.0)
                    & (frame["close_location"] <= p["retest_close_location_max"])
                )

            out.append(
                Hypothesis(
                    f"upper_failed_retest_l{lookback}_d{delay}",
                    "SHORT",
                    regime,
                    "An upper failed auction is retested from below and rejected before short entry.",
                    params,
                    signal,
                )
            )

    for threshold in (0.5, 1.0):
        params = {
            "funding_z_floor": threshold,
            "funding_rollover_max": 0.0,
            "oi_rise_floor": 0.0,
            "flow_min": 0.0,
        }

        def signal(frame: pd.DataFrame, *, t=threshold, p=params) -> pd.Series:
            failed = (
                (frame["high"] > frame["high48_prev"])
                & (frame["close"] < frame["high48_prev"])
                & (frame["close_location"] <= 0.45)
            )
            return (
                failed
                & (frame["positioning_funding_z48"] >= t)
                & (frame["positioning_funding_z48"] <= frame["positioning_funding_z48"].shift(1))
                & (frame["oi_pct_6"] >= p["oi_rise_floor"])
                & (frame["flow_delta"] >= p["flow_min"])
            )

        out.append(
            Hypothesis(
                f"upper_funding_rollover_l48_z{int(threshold * 10):02d}",
                "SHORT",
                regime,
                "Positive funding crowding rolls over at an upper failed auction while OI is not declining.",
                params,
                signal,
            )
        )

    params = {
        "premium_z_floor": 0.75,
        "premium_delta_max_bps": 0.0,
        "basis_z_floor": 0.75,
        "basis_delta_max": 0.0,
    }

    def premium_basis(frame: pd.DataFrame, p=params) -> pd.Series:
        failed = (
            (frame["high"] > frame["high48_prev"])
            & (frame["close"] < frame["high48_prev"])
            & (frame["close_location"] <= 0.45)
        )
        premium_roll = (
            (frame["positioning_premium_z96"] >= p["premium_z_floor"])
            & (frame["positioning_premium_delta4_bps"] <= p["premium_delta_max_bps"])
        )
        basis_roll = (
            (frame["positioning_basis_z96"] >= p["basis_z_floor"])
            & (frame["positioning_basis_delta4_bps"] <= p["basis_delta_max"])
        )
        return failed & (premium_roll | basis_roll) & (frame["flow_delta"] >= 0.0)

    out.append(
        Hypothesis(
            "upper_derivatives_rollover_short",
            "SHORT",
            regime,
            "Perpetual premium or basis is stretched and rolls over at an upper failed auction.",
            params,
            premium_basis,
        )
    )
    return out


def _scope_frames(frames: dict[str, pd.DataFrame], scope_mode: str, scope_start: pd.Timestamp) -> None:
    if scope_mode not in {ALL_CONTEXT, *CANONICAL_REGIMES}:
        raise ValueError(f"unsupported scope: {scope_mode}")
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        if scope_mode == ALL_CONTEXT:
            table.loc[table.index >= scope_start, "regime_id"] = scope_mode
        else:
            table["regime_id"] = table["regime_id"].where(table["regime_id"].eq(scope_mode), "OUT_OF_SCOPE")
        frame.attrs["_contract_regime_table"] = table


def _snapshot(frame: pd.DataFrame) -> str:
    values = pd.util.hash_pandas_object(frame[["open", "high", "low", "close", "volume"]], index=True).to_numpy()
    return hashlib.sha256(values.tobytes()).hexdigest()


def run(
    *,
    symbols: tuple[str, ...] = SYMBOLS,
    scope_days: int = SCOPE_DAYS,
    regime: str = "SIDEWAYS_LOWVOL",
    families: tuple[str, ...] | None = None,
    random_runs: int = 250,
    exit_names: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    if regime not in {ALL_CONTEXT, *CANONICAL_REGIMES}:
        raise ValueError(f"unknown regime: {regime}")
    frames = _load_frames(symbols, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    for symbol, frame in frames.items():
        _attach_positioning(frame, symbol)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    _scope_frames(frames, regime, scope_start)
    wanted = set(families or ())
    hypotheses = [h for h in _upper_hypotheses(regime) if not wanted or h.family in wanted]
    if not hypotheses:
        raise ValueError("no upper-failure hypotheses matched --family")
    wanted_exits = set(exit_names or ())
    exits = tuple(e for e in EXIT_GRID if not wanted_exits or e.name in wanted_exits)
    if not exits:
        raise ValueError("no exit specifications matched --exit")
    data_snapshot = canonical_hash({s: _snapshot(frames[s]) for s in symbols})
    context_snapshot = canonical_hash({s: {"oi_source": frames[s].attrs.get("oi_source", "unknown"), "positioning": True} for s in symbols})
    results: list[dict[str, Any]] = []
    for hypothesis in hypotheses:
        for exit_spec in exits:
            spec = ExperimentSpec(
                experiment_id=f"upper_failure_regime_{hypothesis.hypothesis_id}_{exit_spec.name}",
                candidate_id=f"UPPER_FAILURE_{hypothesis.family.upper()}",
                candidate_version=REPORT_VERSION,
                sleeve="regime_short_research",
                side="SHORT",
                timeframe="1h",
                regime_id=regime,
                symbols=symbols,
                execution_profile=_profile(exit_spec),
                exit_spec=exit_spec,
                data_snapshot_id=data_snapshot,
                context_snapshot_id=context_snapshot,
                holdout_days=max(1, int(round(scope_days * 0.30))),
                random_runs=max(10, int(random_runs)),
            )
            signals = {s: hypothesis.signal_fn(frames[s]).fillna(False).astype(bool) for s in symbols}
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {
                "family": hypothesis.family,
                "hypothesis_id": hypothesis.hypothesis_id,
                "regime": regime,
                "mechanism": hypothesis.mechanism,
                "params": hypothesis.params,
                "selection": "pre_registered_upper_failure_regime_grid",
                "target_net_return_bps": 20000.0,
                "target_is_not_acceptance_gate": True,
            }
            results.append(result)
    return {
        "schema_version": REPORT_VERSION,
        "report": "UPPER_FAILURE_REGIME_SHORT_SEARCH",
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
            "regime": regime,
            "classifier_labels_preserved": regime != ALL_CONTEXT,
            "families": sorted(wanted) if wanted else sorted({h.family for h in hypotheses}),
            "exits": [e.name for e in exits],
        },
        "execution_contract": {
            "profile_family": "closed_candle_next_open_10x_upper_failure_regime_short_v1",
            "non_overlapping_policy": "first_signal_wins_per_symbol",
            "base_and_stress_separate": True,
            "raw_alpha_is_unlevered": True,
        },
        "context_coverage": {
            s: {
                "bars": int((frames[s].index >= scope_start).sum()),
                "oi_non_null": int(frames[s].loc[frames[s].index >= scope_start, "open_interest"].notna().sum()),
                "funding_non_null": int(frames[s].loc[frames[s].index >= scope_start, "funding_rate"].notna().sum()),
                "oi_source": frames[s].attrs.get("oi_source", "unknown"),
            }
            for s in symbols
        },
        "hypotheses": [{"family": h.family, "hypothesis_id": h.hypothesis_id, "regime": h.regime, "mechanism": h.mechanism, "params": h.params} for h in hypotheses],
        "results": results,
        "report_hash": canonical_hash({"results": results, "scope_end": scope_end.isoformat()}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(SYMBOLS))
    parser.add_argument("--regime", choices=[ALL_CONTEXT, *sorted(CANONICAL_REGIMES)], default="SIDEWAYS_LOWVOL")
    parser.add_argument("--family", action="append", dest="families")
    parser.add_argument("--exit", action="append", dest="exit_names")
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=250)
    parser.add_argument("--save", default="analysis/reports/upper_failure_regime_short_search_v1.json")
    args = parser.parse_args()
    report = run(
        symbols=tuple(str(x).upper() for x in args.symbols),
        scope_days=max(60, int(args.scope_days)),
        regime=args.regime,
        families=tuple(args.families) if args.families else None,
        random_runs=max(10, int(args.random_runs)),
        exit_names=tuple(args.exit_names) if args.exit_names else None,
    )
    path = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()

