# -*- coding: utf-8 -*-
"""Research-only all-context upper-failure SHORT search.

This complements the downside-flush experiment.  The causal story is that an
upper auction fails (or buy aggression is absorbed), then price confirms
weakness.  It is evaluated across all declared regimes because the regime
classifier can be sparse; the event itself remains the state filter.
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
from analysis.strategy_factory.regime_mechanism_search import Hypothesis, _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.sideways_lowvol_short_mechanism_lab_v4 import _attach_positioning  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
ALL_REGIME = "ALL_CONTEXT"
BALANCE_REGIME = "BALANCE_ENVELOPE"
SCOPE_DAYS = 730
REPORT_VERSION = "upper_failure_short_research_v1"


def _profile(exit_spec: ExitSpec) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_upper_failure_short_v1",
        timeframe="1h",
        horizon_bars=exit_spec.horizon_bars,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def _upper_hypotheses() -> list[Hypothesis]:
    out: list[Hypothesis] = []
    for lookback, z_floor in ((20, 0.25), (20, 0.75), (48, 0.25), (48, 0.75)):
        params = {
            "auction_lookback_bars": float(lookback),
            "z_floor": z_floor,
            "close_location_max": 0.45,
            "flow_min": 0.0,
        }

        def signal(frame: pd.DataFrame, *, lb=lookback, p=params) -> pd.Series:
            upper = frame["high"].rolling(lb, min_periods=lb).max().shift(1)
            return (
                (frame["high"] > upper)
                & (frame["close"] < upper)
                & (frame["z48"] >= p["z_floor"])
                & (frame["close_location"] <= p["close_location_max"])
                & (frame["flow_delta"] >= p["flow_min"])
            )

        out.append(
            Hypothesis(
                f"upper_failed_auction_l{lookback}_z{int(z_floor * 100):02d}",
                "SHORT",
                ALL_REGIME,
                "An upper auction fails to hold above the prior ceiling while buy flow is unable to gain acceptance.",
                params,
                signal,
            )
        )

    params = {"lookback": 20.0, "large_buy_quantile": 0.95, "large_delta_min": 0.02, "close_location_max": 0.45}

    def buy_absorption(frame: pd.DataFrame, p=params) -> pd.Series:
        return (
            (frame["agg_large_buy_quote_50k"] > frame["large_buy_p95_240"])
            & (frame["large_delta_ratio_50k"] > p["large_delta_min"])
            & (frame["high"] > frame["high20_prev"])
            & (frame["close"] < frame["high20_prev"])
            & (frame["close_location"] <= p["close_location_max"])
        )

    out.append(Hypothesis("upper_buy_absorption_reject", "SHORT", ALL_REGIME, "Large aggressive buying is absorbed at the upper boundary and closes back below it.", params, buy_absorption))

    for delay in (1, 2):
        params = {"confirmation_delay_bars": float(delay), "close_location_max": 0.50, "flow_max": 0.0}

        def flow_confirm(frame: pd.DataFrame, *, d=delay, p=params) -> pd.Series:
            setup = (frame["high"] > frame["high48_prev"]) & (frame["close"] < frame["high48_prev"])
            return (
                setup.shift(d).fillna(False)
                & (frame["close"] < frame["close"].shift(1))
                & (frame["flow_delta"] <= p["flow_max"])
                & (frame["close_location"] <= p["close_location_max"])
            )

        out.append(
            Hypothesis(
                f"upper_failed_flow_confirm_d{delay}",
                "SHORT",
                ALL_REGIME,
                "An upper failure is only entered after a later closed candle confirms lower close and negative flow.",
                params,
                flow_confirm,
            )
        )

    # Positioning is kept as an independent mechanism rather than silently
    # being mixed into the geometry family.
    for threshold in (0.5, 1.0):
        params = {"positioning_funding_z48_min": threshold, "close_location_max": 0.45, "flow_min": 0.0}

        def funding(frame: pd.DataFrame, *, t=threshold, p=params) -> pd.Series:
            return (
                (frame["high"] > frame["high48_prev"])
                & (frame["close"] < frame["high48_prev"])
                & (frame["close_location"] <= p["close_location_max"])
                & (frame["positioning_funding_z48"] >= t)
                & (frame["flow_delta"] >= p["flow_min"])
            )

        out.append(
            Hypothesis(
                f"upper_funding_crowding_failure_z{int(threshold * 10):02d}",
                "SHORT",
                ALL_REGIME,
                "Positive futures funding crowding is rejected at an upper auction failure.",
                params,
                funding,
            )
        )
    return out


EXIT_GRID = (
    ExitSpec("fixed_4", 4),
    ExitSpec("fixed_8", 8),
    ExitSpec("fixed_12", 12),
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


def _snapshot(frame: pd.DataFrame) -> str:
    cols = ["open", "high", "low", "close", "volume"]
    return hashlib.sha256(pd.util.hash_pandas_object(frame[cols], index=True).to_numpy().tobytes()).hexdigest()


def run(*, scope_days: int = SCOPE_DAYS, balance_envelope: bool = False) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_regime = BALANCE_REGIME if balance_envelope else ALL_REGIME
    for symbol, frame in frames.items():
        _attach_positioning(frame, symbol)
        table = frame.attrs["_contract_regime_table"].copy()
        if balance_envelope:
            balance = (
                (table["efficiency_96"] <= 0.45)
                & (table["atr_rank_240"] <= 0.80)
                & (table["shock_ratio"] < 1.50)
            )
            table["regime_id"] = scope_regime
            table.loc[~balance.fillna(False), "regime_id"] = "OUT_OF_SCOPE"
        else:
            table["regime_id"] = scope_regime
        frame.attrs["_contract_regime_table"] = table
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    hypotheses = [replace(item, regime=scope_regime) for item in _upper_hypotheses()]
    context_snapshot = canonical_hash(
        {
            symbol: {
                "oi_source": frames[symbol].attrs.get("oi_source", "unknown"),
                "positioning": "funding_z48+aggtrade_large_flow",
            }
            for symbol in SYMBOLS
        }
    )
    data_snapshot = canonical_hash({symbol: _snapshot(frames[symbol]) for symbol in SYMBOLS})
    results: list[dict[str, Any]] = []
    for hypothesis in hypotheses:
        for exit_spec in EXIT_GRID:
            spec = ExperimentSpec(
                experiment_id=f"upper_failure_{hypothesis.hypothesis_id}_{exit_spec.name}",
                candidate_id="UPPER_FAILURE_SHORT_RESEARCH",
                candidate_version=REPORT_VERSION,
                sleeve="mechanism_research",
                side="SHORT",
                timeframe="1h",
                regime_id=scope_regime,
                symbols=SYMBOLS,
                execution_profile=_profile(exit_spec),
                exit_spec=exit_spec,
                data_snapshot_id=data_snapshot,
                context_snapshot_id=context_snapshot,
                holdout_days=max(1, int(round(scope_days * 0.30))),
                random_runs=250,
            )
            signals = {}
            for symbol in SYMBOLS:
                value = hypothesis.signal_fn(frames[symbol]).fillna(False).astype(bool)
                signals[symbol] = value & (value.index >= scope_start)
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {
                "family": hypothesis.family,
                "hypothesis_id": hypothesis.hypothesis_id,
                "mechanism": hypothesis.mechanism,
                "params": hypothesis.params,
                "scope_label": (
                    "ALL_CONTEXT_NOT_REGIME_FILTERED"
                    if not balance_envelope
                    else "BALANCE_ENVELOPE_EFFICIENCY045_ATRRANK080_NO_SHOCK"
                ),
                "selection": "pre_registered_upper_failure_grid",
                "target_net_return_bps": 20000.0,
                "target_is_not_acceptance_gate": True,
            }
            results.append(result)
    return {
        "schema_version": REPORT_VERSION,
        "report": "UPPER_FAILURE_SHORT_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {
            "symbols": list(SYMBOLS),
            "timeframe": "1h",
            "scope_days": int(scope_days),
            "scope_start": scope_start.isoformat(),
            "scope_end": scope_end.isoformat(),
            "recent_days": 120,
            "holdout_days": max(1, int(round(scope_days * 0.30))),
            "regime": scope_regime,
            "regime_policy": (
                "mechanism-defined event evaluated across all declared regime labels"
                if not balance_envelope
                else "mechanism-defined event gated by efficiency<=0.45, atr_rank<=0.80 and shock_ratio<1.50"
            ),
        },
        "execution_contract": {
            "profile_family": "closed_candle_next_open_10x_upper_failure_short_v1",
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
            for symbol in SYMBOLS
        },
        "hypotheses": [
            {"family": item.family, "hypothesis_id": item.hypothesis_id, "mechanism": item.mechanism, "params": item.params}
            for item in hypotheses
        ],
        "results": results,
        "report_hash": canonical_hash({"results": results, "scope_end": scope_end.isoformat()}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--balance-envelope", action="store_true", help="gate events with the wider explicit balance envelope")
    parser.add_argument("--save", default="analysis/reports/upper_failure_short_research_v1.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), balance_envelope=bool(args.balance_envelope))
    path = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
