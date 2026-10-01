# -*- coding: utf-8 -*-
"""Research-only LONG mechanism for a causal balance-to-upside continuation.

The mechanism is deliberately narrower than an all-market momentum screen:
the canonical classifier must be in its low-volatility range or transition
state, volatility must remain below the shock envelope, and the closed candle
must show upper-half location, positive 24h drift and positive taker flow.

This module only emits validation reports.  It never writes a candidate,
active strategy, shadow pointer or live configuration.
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
REGIME = "BALANCE_ENVELOPE"
SCOPE_DAYS = 730
REPORT_VERSION = "balance_envelope_upside_long_research_v1"

EXIT_GRID = (
    ExitSpec("fixed_24", 24),
    ExitSpec("fixed_48", 48),
    ExitSpec("fixed_72", 72),
    ExitSpec("protected_2atr_1r_48", 48, stop_atr_mult=2.0, target_rr=1.0),
)


def _profile(exit_spec: ExitSpec) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_balance_envelope_upside_long_v1",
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
class UpsideHypothesis:
    family: str
    range_position_floor: float = 0.60
    return24_floor: float = 0.00
    flow_floor: float = 0.02
    rvol_floor: float = 1.00
    peer_floor: float = 0.00
    ema_slope_floor: float = 0.00
    efficiency_floor: float = 0.00

    @property
    def mechanism(self) -> str:
        return (
            "Within a low-volatility balance envelope, upper-half location, "
            "positive 24h drift, positive taker flow and participation indicate "
            "upside acceptance rather than a lower-band reversal."
        )


def _hypotheses() -> tuple[UpsideHypothesis, ...]:
    # Declared before the run: these are mechanism ablations, not a post-hoc
    # optimizer.  The baseline is the near-20k discovery result; the other
    # variants test whether trend slope, breadth, flow intensity or efficiency
    # repairs its timing/stress weaknesses.
    return (
        UpsideHypothesis("upside_acceptance_baseline"),
        UpsideHypothesis("upside_acceptance_flow05", flow_floor=0.05),
        UpsideHypothesis("upside_acceptance_peer02", peer_floor=0.002),
        UpsideHypothesis("upside_acceptance_slope02", ema_slope_floor=0.002),
        UpsideHypothesis("upside_acceptance_slope05", ema_slope_floor=0.005),
        UpsideHypothesis("upside_acceptance_eff10", efficiency_floor=0.10),
        UpsideHypothesis("upside_acceptance_pos65", range_position_floor=0.65),
        UpsideHypothesis("upside_acceptance_pos70", range_position_floor=0.70),
        UpsideHypothesis(
            "upside_acceptance_flow05_peer02_slope02",
            flow_floor=0.05,
            peer_floor=0.002,
            ema_slope_floor=0.002,
        ),
    )


def _scope_frames(frames: dict[str, pd.DataFrame], scope_start: pd.Timestamp) -> dict[str, int]:
    """Mark the wider, research-only balance envelope on causal features.

    The label is low-vol or transition from the stable classifier, bounded by
    the same closed-candle efficiency/ATR/shock measurements used by the
    regime contract.  Counts are returned for the lineage section.
    """

    counts: dict[str, int] = {}
    for symbol, frame in frames.items():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        source = table["regime_id"].astype(str)
        balance = (
            source.isin(("SIDEWAYS_LOWVOL", "TRANSITION"))
            & (table["efficiency_96"] <= 0.45)
            & (table["atr_rank_240"] <= 0.80)
            & (table["shock_ratio"] < 1.50)
        )
        # Replace the canonical source label with the explicit research-only
        # envelope so ExperimentSpec can select the union without silently
        # accepting unrelated regimes.
        table["regime_id"] = table["regime_id"].where(~balance, REGIME)
        table["regime_id"] = table["regime_id"].where(table["regime_id"].eq(REGIME), "OUT_OF_SCOPE")
        frame.attrs["_contract_regime_table"] = table
        counts[symbol] = int(balance.sum())
    return counts


def _snapshot(frame: pd.DataFrame) -> str:
    payload = frame[["open", "high", "low", "close", "volume"]]
    return hashlib.sha256(
        pd.util.hash_pandas_object(payload, index=True).to_numpy().tobytes()
    ).hexdigest()


def _signals(frame: pd.DataFrame, hypothesis: UpsideHypothesis) -> pd.Series:
    # All terms are measured on the closed signal candle N.  Entry is fixed by
    # the execution profile at N+1 open; no future return is used in a signal.
    value = frame["ema24"] / frame["ema24"].shift(12) - 1.0
    return (
        (frame["range_position48"] >= hypothesis.range_position_floor)
        & (frame["return24"] >= hypothesis.return24_floor)
        & (frame["close"] > frame["ema24"])
        & (frame["flow_delta"] >= hypothesis.flow_floor)
        & (frame["rvol20"] >= hypothesis.rvol_floor)
        & (frame["peer_basket_return_24"] >= hypothesis.peer_floor)
        & (value >= hypothesis.ema_slope_floor)
        & (frame["efficiency_96"] >= hypothesis.efficiency_floor)
    ).fillna(False).astype(bool)


def run(
    *,
    symbols: tuple[str, ...] = SYMBOLS,
    scope_days: int = SCOPE_DAYS,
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
    balance_counts = _scope_frames(frames, scope_start)
    hypotheses = tuple(
        item for item in _hypotheses() if not family_names or item.family in set(family_names)
    )
    exits = tuple(item for item in EXIT_GRID if not exit_names or item.name in set(exit_names))
    data_snapshot = canonical_hash({symbol: _snapshot(frames[symbol]) for symbol in symbols})
    context_snapshot = canonical_hash(
        {symbol: {"flow": "aggtrade_1h", "regime": "closed_candle_balance_envelope"} for symbol in symbols}
    )
    results: list[dict[str, Any]] = []
    for hypothesis in hypotheses:
        signals = {symbol: _signals(frames[symbol], hypothesis) for symbol in symbols}
        for exit_spec in exits:
            spec = ExperimentSpec(
                experiment_id=f"balance_envelope_{hypothesis.family}_{exit_spec.name}",
                candidate_id="BALANCE_ENVELOPE_UPSIDE_LONG",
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
                "hypothesis_id": hypothesis.family,
                "regime": REGIME,
                "mechanism": hypothesis.mechanism,
                "params": {
                    "range_position_floor": hypothesis.range_position_floor,
                    "return24_floor": hypothesis.return24_floor,
                    "flow_floor": hypothesis.flow_floor,
                    "rvol_floor": hypothesis.rvol_floor,
                    "peer_floor": hypothesis.peer_floor,
                    "ema_slope_floor": hypothesis.ema_slope_floor,
                    "efficiency_floor": hypothesis.efficiency_floor,
                },
                "selection": "pre_registered_balance_envelope_upside_grid",
                "target_net_return_bps": 20000.0,
                "target_is_not_acceptance_gate": True,
            }
            results.append(result)
    return {
        "schema_version": REPORT_VERSION,
        "report": "BALANCE_ENVELOPE_UPSIDE_LONG_RESEARCH",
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
            "regime_policy": "stable SIDEWAYS_LOWVOL or TRANSITION, efficiency<=0.45, atr_rank<=0.80, shock_ratio<1.50",
            "families": [item.family for item in hypotheses],
            "exits": [item.name for item in exits],
        },
        "execution_contract": {
            "profile_family": "closed_candle_next_open_10x_balance_envelope_upside_long_v1",
            "non_overlapping_policy": "first_signal_wins_per_symbol",
            "base_and_stress_separate": True,
            "raw_alpha_is_unlevered": True,
        },
        "balance_envelope_counts": balance_counts,
        "hypotheses": [
            {
                "family": item.family,
                "regime": REGIME,
                "mechanism": item.mechanism,
                "params": {
                    "range_position_floor": item.range_position_floor,
                    "return24_floor": item.return24_floor,
                    "flow_floor": item.flow_floor,
                    "rvol_floor": item.rvol_floor,
                    "peer_floor": item.peer_floor,
                    "ema_slope_floor": item.ema_slope_floor,
                    "efficiency_floor": item.efficiency_floor,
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
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=250)
    parser.add_argument("--family", action="append", dest="family_names")
    parser.add_argument(
        "--save",
        default="analysis/reports/balance_envelope_upside_long_research_v1.json",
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
