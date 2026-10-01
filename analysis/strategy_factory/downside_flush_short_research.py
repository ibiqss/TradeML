# -*- coding: utf-8 -*-
"""Research-only downside-flush SHORT search.

This is deliberately not a regime-label strategy.  It tests a causal event
story across the complete 730-day input window:

    local support break -> abnormal aggressive selling -> acceptance below
    the level -> short continuation, with a bounded ATR/trailing exit.

The purpose is to measure whether the downside impulse itself is a useful
mechanism.  It does not create a candidate, shadow bundle, active config or
live order.  All rows use the same closed-candle/next-open contract as the
other research labs and are validated with non-overlapping events.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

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


SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
ALL_REGIME = "ALL_CONTEXT"
PREFLUSH_REGIME = "PREFLUSH_BALANCE"
REPORT_VERSION = "downside_flush_short_research_v2_regime_scoped"
CANONICAL_REGIMES = frozenset({
    "SIDEWAYS_LOWVOL",
    "SIDEWAYS_SHOCK",
    "HIGH_VOL_TREND",
    "TRANSITION",
})


def _profile(exit_spec: ExitSpec, *, latency_bars: int = 0) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_downside_flush_short_v1",
        timeframe="1h",
        horizon_bars=exit_spec.horizon_bars,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
        entry_latency_bars=int(latency_bars),
    )


def _floor(frame: pd.DataFrame, lookback: int) -> pd.Series:
    column = f"low{lookback}_prev"
    if column in frame.columns:
        return frame[column]
    return frame["low"].rolling(lookback, min_periods=lookback).min().shift(1)


def _flush_hypotheses() -> list[Hypothesis]:
    """Return a small pre-registered grid of distinct causal mechanisms."""

    out: list[Hypothesis] = []
    # The 10k feed is more frequent; the 50k feed is stricter.  These are
    # mechanism variants, not post-hoc threshold optimization.
    for lookback, flow_family, expansion, close_max in (
        (20, "10k", 1.05, 0.40),
        (20, "50k", 1.05, 0.40),
        (48, "10k", 1.05, 0.40),
        (48, "50k", 1.05, 0.40),
    ):
        params = {
            "support_lookback_bars": float(lookback),
            "flow_family": flow_family,
            "range_expansion_min": expansion,
            "close_location_max": close_max,
            "taker_buy_ratio_max": 0.48,
        }

        def signal(frame: pd.DataFrame, *, lb=lookback, ff=flow_family, p=params) -> pd.Series:
            support = _floor(frame, lb)
            if ff == "50k":
                flow = (frame["agg_large_sell_quote_50k"] > frame["large_sell_p95_240"]) & (
                    frame["large_delta_ratio_50k"] <= -0.02
                )
            else:
                flow = (frame["agg_large_sell_quote_10k"] > frame["sell_p90_10k_240"]) & (
                    frame["large_delta_ratio_10k"] <= -0.03
                )
            return (
                (frame["low"] < support)
                & (frame["close"] < support)
                & ((frame["range"] / frame["range20_mean"]) >= p["range_expansion_min"])
                & flow
                & (frame["taker_buy_ratio"] <= p["taker_buy_ratio_max"])
                & (frame["close_location"] <= p["close_location_max"])
            )

        out.append(
            Hypothesis(
                f"downside_flush_acceptance_l{lookback}_{flow_family}",
                "SHORT",
                ALL_REGIME,
                "Aggressive sell imbalance accepts below a prior support after range expansion; short continuation seeks the downside impulse.",
                params,
                signal,
            )
        )

    # A separate positioning story: price breaks support while OI rises,
    # consistent with new shorts joining rather than an exhausted liquidation.
    for lookback in (20, 48):
        params = {
            "support_lookback_bars": float(lookback),
            "flow_family": "10k",
            "range_expansion_min": 1.05,
            "close_location_max": 0.40,
            "taker_buy_ratio_max": 0.48,
            "oi_rise_6_min": 0.01,
        }

        def signal(frame: pd.DataFrame, *, lb=lookback, p=params) -> pd.Series:
            support = _floor(frame, lb)
            flow = (frame["agg_large_sell_quote_10k"] > frame["sell_p90_10k_240"]) & (
                frame["large_delta_ratio_10k"] <= -0.03
            )
            return (
                (frame["low"] < support)
                & (frame["close"] < support)
                & ((frame["range"] / frame["range20_mean"]) >= p["range_expansion_min"])
                & flow
                & (frame["taker_buy_ratio"] <= p["taker_buy_ratio_max"])
                & (frame["close_location"] <= p["close_location_max"])
                & (frame["oi_pct_6"] >= p["oi_rise_6_min"])
            )

        out.append(
            Hypothesis(
                f"downside_flush_oi_rising_l{lookback}",
                "SHORT",
                ALL_REGIME,
                "A support acceptance flush with aggressive sell flow and rising OI, separating new-short continuation from liquidation exhaustion.",
                params,
                signal,
            )
        )

    # Delayed confirmation is deliberately a different event: a first support
    # break is not traded until the next closed bar remains below that support.
    for lookback in (20, 48):
        params = {
            "support_lookback_bars": float(lookback),
            "confirmation_delay_bars": 1.0,
            "range_expansion_min": 1.05,
            "close_location_max": 0.45,
            "taker_buy_ratio_max": 0.50,
        }

        def signal(frame: pd.DataFrame, *, lb=lookback, p=params) -> pd.Series:
            support = _floor(frame, lb)
            setup = (
                (frame["low"] < support)
                & (frame["close"] < support)
                & ((frame["range"] / frame["range20_mean"]) >= p["range_expansion_min"])
                & (frame["agg_large_sell_quote_10k"] > frame["sell_p90_10k_240"])
                & (frame["large_delta_ratio_10k"] <= -0.03)
            )
            prior_support = support.shift(1)
            return (
                setup.shift(1).fillna(False)
                & (frame["close"] < prior_support)
                & (frame["close"] <= frame["close"].shift(1))
                & (frame["taker_buy_ratio"] <= p["taker_buy_ratio_max"])
                & (frame["close_location"] <= p["close_location_max"])
            )

        out.append(
            Hypothesis(
                f"downside_flush_delayed_confirm_l{lookback}",
                "SHORT",
                ALL_REGIME,
                "The initial support flush must hold below the level for one more closed candle before continuation entry.",
                params,
                signal,
            )
        )

    # Retest entry: do not sell the first flush candle.  Wait for price to
    # revisit the broken support from below and close back under it.  This is
    # a distinct execution mechanism and should improve average excursion
    # without relying on a future outcome.
    for lookback, delay in ((20, 1), (20, 2), (48, 1), (48, 2)):
        params = {
            "support_lookback_bars": float(lookback),
            "retest_delay_bars": float(delay),
            "range_expansion_min": 1.05,
            "setup_close_location_max": 0.45,
            "retest_close_location_max": 0.45,
            "taker_buy_ratio_max": 0.50,
        }

        def signal(frame: pd.DataFrame, *, lb=lookback, d=delay, p=params) -> pd.Series:
            support = _floor(frame, lb)
            breakdown = (
                (frame["low"] < support)
                & (frame["close"] < support)
                & ((frame["range"] / frame["range20_mean"]) >= p["range_expansion_min"])
                & (frame["agg_large_sell_quote_10k"] > frame["sell_p90_10k_240"])
                & (frame["large_delta_ratio_10k"] <= -0.03)
                & (frame["close_location"] <= p["setup_close_location_max"])
            )
            level = support.where(breakdown).shift(d)
            return (
                breakdown.shift(d).fillna(False)
                & level.notna()
                & (frame["high"] >= level)
                & (frame["close"] < level)
                & (frame["close"] <= frame["close"].shift(1))
                & (frame["taker_buy_ratio"] <= p["taker_buy_ratio_max"])
                & (frame["close_location"] <= p["retest_close_location_max"])
            )

        out.append(
            Hypothesis(
                f"downside_flush_break_retest_l{lookback}_d{delay}",
                "SHORT",
                ALL_REGIME,
                "A downside flush breaks support, then an aloft retest rejects from below before the short entry.",
                params,
                signal,
            )
        )

    # Forced-flow acceptance variants from the earlier motif lab, rewritten
    # here on the canonical contract.  They are included as separate causal
    # stories so an old fixed-horizon result cannot be mistaken for parity.
    params = {
        "flow_quantile": 0.90,
        "range_expansion_min": 1.05,
        "close_location_max": 0.35,
        "taker_buy_ratio_max": 0.48,
    }

    def large_sell_acceptance(frame: pd.DataFrame, p=params) -> pd.Series:
        sell_p90 = frame["agg_large_sell_quote_50k"].rolling(240, min_periods=120).quantile(0.90).shift(1)
        accepted_down = (
            (frame["close"] < frame["low20_prev"])
            & (frame["close_location"] <= p["close_location_max"])
            & ((frame["range"] / frame["range20_mean"]) >= p["range_expansion_min"])
        )
        return (
            (frame["agg_large_sell_quote_50k"] > sell_p90)
            & (frame["large_delta_ratio_50k"] < -0.01)
            & accepted_down
            & (frame["taker_buy_ratio"] <= p["taker_buy_ratio_max"])
        )

    out.append(
        Hypothesis(
            "large_sell_acceptance_short",
            "SHORT",
            ALL_REGIME,
            "Abnormal 50k sell flow is accepted below the prior 20h low, indicating continuation rather than a failed breakdown.",
            params,
            large_sell_acceptance,
        )
    )

    params = {"followthrough_delay_bars": 1.0, "prior_delta_max": -0.005, "close_location_max": 0.45}

    def sell_followthrough(frame: pd.DataFrame, p=params) -> pd.Series:
        accepted_down = (
            (frame["close"] < frame["low20_prev"])
            & (frame["close_location"] <= 0.35)
            & ((frame["range"] / frame["range20_mean"]) >= 1.05)
        )
        return (
            accepted_down.shift(1).fillna(False)
            & (frame["close"] < frame["low"].shift(1))
            & (frame["large_delta_ratio_50k"].shift(1) < p["prior_delta_max"])
            & (frame["close_location"] <= p["close_location_max"])
        )

    out.append(
        Hypothesis(
            "large_sell_acceptance_followthrough_short",
            "SHORT",
            ALL_REGIME,
            "A prior accepted sell impulse is followed by another lower close before entry.",
            params,
            sell_followthrough,
        )
    )

    params = {"cumulative_delta_bars": 6.0, "cumulative_delta_max": -0.08, "close_location_max": 0.40, "taker_delta_max": 0.02}

    def multi_bar_sell(frame: pd.DataFrame, p=params) -> pd.Series:
        cumulative = frame["large_delta_ratio_50k"].rolling(6, min_periods=4).sum()
        local_low = frame["low"].rolling(6, min_periods=4).min().shift(1)
        return (
            (cumulative < p["cumulative_delta_max"])
            & (frame["close"] <= local_low)
            & (frame["close_location"] <= p["close_location_max"])
            & (frame["delta_ratio"] <= p["taker_delta_max"])
        )

    out.append(
        Hypothesis(
            "multi_bar_sell_pressure_acceptance_short",
            "SHORT",
            ALL_REGIME,
            "Three-to-six-hour cumulative large-sell pressure is accepted at local lows.",
            params,
            multi_bar_sell,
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


def _set_scope(frames: dict[str, pd.DataFrame], scope_mode: str) -> str:
    """Make the no-label experiment explicit instead of silently ignoring regimes."""

    if scope_mode not in {ALL_REGIME, PREFLUSH_REGIME, *CANONICAL_REGIMES}:
        raise ValueError(f"unsupported scope_mode: {scope_mode}")
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        if scope_mode == PREFLUSH_REGIME:
            # Use only information available before the signal candle.  The
            # flush itself may expand volatility; the prior bar must have been
            # a low-efficiency balance for this transition experiment.
            pre_balance = (
                (table["efficiency_96"].shift(1) <= 0.45)
                & (table["atr_rank_240"].shift(1) <= 0.80)
            )
            table["regime_id"] = scope_mode
            table.loc[~pre_balance.fillna(False), "regime_id"] = "OUT_OF_SCOPE"
        elif scope_mode == ALL_REGIME:
            table["regime_id"] = scope_mode
        else:
            # Preserve the classifier's causal labels.  The previous code
            # replaced every label with the requested regime, which made a
            # supposedly regime-specific run identical to ALL_CONTEXT.
            table["regime_id"] = table["regime_id"].where(
                table["regime_id"].eq(scope_mode), "OUT_OF_SCOPE"
            )
        frame.attrs["_contract_regime_table"] = table
    return scope_mode


def _all_context(frames: dict[str, pd.DataFrame]) -> None:
    """Backward-compatible helper for callers that need the all-context scope."""

    _set_scope(frames, ALL_REGIME)


def _snapshot(frame: pd.DataFrame) -> str:
    cols = ["open", "high", "low", "close", "volume"]
    return hashlib.sha256(pd.util.hash_pandas_object(frame[cols], index=True).to_numpy().tobytes()).hexdigest()


def run(
    *,
    symbols: tuple[str, ...] = SYMBOLS,
    scope_days: int = SCOPE_DAYS,
    base_latency_bars: int = 0,
    scope_mode: str = ALL_REGIME,
    families: tuple[str, ...] | None = None,
    random_runs: int = 250,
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
    scope_mode = _set_scope(frames, scope_mode)
    hypotheses = [
        replace(item, regime=scope_mode)
        for item in _flush_hypotheses()
        if not families or item.family in set(families)
    ]
    if not hypotheses:
        raise ValueError("no hypotheses selected; check --family values")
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
        for exit_spec in EXIT_GRID:
            profile = _profile(exit_spec, latency_bars=base_latency_bars)
            spec = ExperimentSpec(
                experiment_id=f"downside_flush_{hypothesis.hypothesis_id}_{exit_spec.name}",
                candidate_id="DOWNSIDE_FLUSH_SHORT_RESEARCH",
                candidate_version=REPORT_VERSION,
                sleeve="mechanism_research",
                side="SHORT",
                timeframe="1h",
                regime_id=scope_mode,
                symbols=symbols,
                execution_profile=profile,
                exit_spec=exit_spec,
                data_snapshot_id=canonical_hash({symbol: _snapshot(frames[symbol]) for symbol in symbols}),
                context_snapshot_id=context_snapshot,
                holdout_days=max(1, int(round(scope_days * 0.30))),
                random_runs=max(10, int(random_runs)),
                base_latency_bars=int(base_latency_bars),
            )
            signals = {}
            for symbol in symbols:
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
                    if scope_mode == ALL_REGIME
                    else (
                        "PREFLUSH_BALANCE_EFFICIENCY045_ATRRANK080_PRIOR_BAR"
                        if scope_mode == PREFLUSH_REGIME
                        else f"CLASSIFIER_REGIME_{scope_mode}"
                    )
                ),
                "selection": "pre_registered_downside_flush_grid",
                "target_net_return_bps": 20000.0,
                "target_is_not_acceptance_gate": True,
            }
            results.append(result)
    return {
        "schema_version": REPORT_VERSION,
        "report": "DOWNSIDE_FLUSH_SHORT_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {
            "symbols": list(symbols),
            "timeframe": "1h",
            "scope_days": int(scope_days),
            "scope_start": scope_start.isoformat(),
            "scope_end": scope_end.isoformat(),
            "recent_days": 120,
            "holdout_days": max(1, int(round(scope_days * 0.30))),
            "regime": scope_mode,
            "regime_policy": (
                "mechanism-defined event evaluated across all declared regime labels"
                if scope_mode == ALL_REGIME
                else (
                    "signal candle requires prior closed bar efficiency<=0.45 and atr_rank<=0.80"
                    if scope_mode == PREFLUSH_REGIME
                    else f"classifier regime_id == {scope_mode}; all other bars are OUT_OF_SCOPE"
                )
            ),
            "families": list(families) if families else [item.family for item in hypotheses],
        },
        "execution_contract": {
            "profile_family": "closed_candle_next_open_10x_downside_flush_short_v1",
            "non_overlapping_policy": "first_signal_wins_per_symbol",
            "base_and_stress_separate": True,
            "raw_alpha_is_unlevered": True,
            "base_latency_bars": int(base_latency_bars),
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
            {"family": item.family, "hypothesis_id": item.hypothesis_id, "mechanism": item.mechanism, "params": item.params}
            for item in hypotheses
        ],
        "results": results,
        "report_hash": canonical_hash({"results": results, "scope_end": scope_end.isoformat()}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(SYMBOLS))
    parser.add_argument("--latency-bars", type=int, default=0)
    parser.add_argument("--preflush-balance", action="store_true", help="require the prior closed bar to be in the explicit balance envelope")
    parser.add_argument(
        "--regime",
        choices=sorted(CANONICAL_REGIMES),
        help="restrict the experiment to the classifier's causal regime label",
    )
    parser.add_argument(
        "--family",
        action="append",
        dest="families",
        help="run only this pre-registered mechanism family (repeatable)",
    )
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=250, help="random timing repetitions for diagnostics")
    parser.add_argument("--save", default="analysis/reports/downside_flush_short_research_v1.json")
    args = parser.parse_args()
    if args.regime and args.preflush_balance:
        parser.error("--regime and --preflush-balance are mutually exclusive")
    report = run(
        symbols=tuple(str(item).upper() for item in args.symbols),
        scope_days=max(60, int(args.scope_days)),
        base_latency_bars=max(0, int(args.latency_bars)),
        scope_mode=(args.regime or (PREFLUSH_REGIME if args.preflush_balance else ALL_REGIME)),
        families=tuple(args.families) if args.families else None,
        random_runs=max(10, int(args.random_runs)),
    )
    path = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
