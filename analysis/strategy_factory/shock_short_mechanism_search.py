# -*- coding: utf-8 -*-
"""Research-only SIDEWAYS_SHOCK SHORT mechanism search.

The classifier state is part of the experiment contract.  Each hypothesis
describes a different causal explanation for an upside shock failing:
absorption, positioning exhaustion, negative-flow confirmation, repeated
rejection, or derivatives crowding rollover.  The module is observation-only
and cannot create a candidate, bundle, active config or live order.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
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
    evaluate_experiment,
    save_report,
)
from analysis.strategy_factory.sideways_lowvol_short_mechanism_lab_v4 import _attach_positioning  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "SIDEWAYS_SHOCK"
TRANSITION_REGIME = "SHOCK_TRANSITION"
SCOPE_DAYS = 730
REPORT_VERSION = "shock_short_mechanism_search_v1"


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
        profile_id="closed_candle_next_open_10x_shock_short_v1",
        timeframe="1h",
        horizon_bars=exit_spec.horizon_bars,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def _shock_hypotheses(regime: str = REGIME) -> list[Hypothesis]:
    out: list[Hypothesis] = []
    for wick_floor in (0.45, 0.60):
        params = {
            "shock_ratio_min": 1.50,
            "upper_wick_ratio_min": wick_floor,
            "large_buy_quantile": 0.95,
            "large_delta_min": 0.02,
            "close_location_max": 0.35,
        }

        def signal(frame: pd.DataFrame, *, wf=wick_floor, p=params) -> pd.Series:
            candle_range = frame["range"].replace(0.0, np.nan)
            upper_wick = frame["high"] - frame[["open", "close"]].max(axis=1)
            failed = (frame["high"] > frame["high20_prev"]) & (frame["close"] < frame["high20_prev"])
            return (
                (frame["shock_ratio"] >= p["shock_ratio_min"])
                & failed
                & ((upper_wick / candle_range) >= wf)
                & (frame["agg_large_buy_quote_50k"] > frame["large_buy_p95_240"])
                & (frame["large_delta_ratio_50k"] >= p["large_delta_min"])
                & (frame["close_location"] <= p["close_location_max"])
            )

        out.append(Hypothesis(
            f"shock_upper_wick_absorption_w{int(wick_floor * 100):02d}",
            "SHORT", regime,
            "A volatility-shock upper wick absorbs abnormal aggressive buying and closes back below the prior ceiling.",
            params, signal,
        ))

    for oi_floor, funding_floor in ((-0.01, 0.0), (-0.03, 0.25)):
        params = {
            "shock_ratio_min": 1.50,
            "oi_change_max": oi_floor,
            "funding_z_min": funding_floor,
            "large_delta_min": 0.01,
            "close_location_max": 0.40,
        }

        def signal(frame: pd.DataFrame, *, od=oi_floor, ff=funding_floor, p=params) -> pd.Series:
            failed = (frame["high"] > frame["high20_prev"]) & (frame["close"] < frame["high20_prev"])
            return (
                (frame["shock_ratio"] >= p["shock_ratio_min"])
                & failed
                & (frame["oi_pct_6"] <= od)
                & (frame["funding_z_48"] >= ff)
                & (frame["large_delta_ratio_50k"] >= p["large_delta_min"])
                & (frame["close_location"] <= p["close_location_max"])
            )

        out.append(Hypothesis(
            f"shock_oi_exhaustion_short_oi{int(abs(oi_floor) * 100):02d}_f{int(funding_floor * 100):02d}",
            "SHORT", regime,
            "An upside shock fails while OI contracts and funding remains crowded, signalling exhausted short-covering.",
            params, signal,
        ))

    params = {
        "shock_ratio_min": 1.50,
        "oi_change_min": 0.01,
        "funding_z_min": 0.0,
        "large_delta_min": 0.01,
        "close_location_max": 0.40,
    }

    def oi_rise(frame: pd.DataFrame, p=params) -> pd.Series:
        failed = (frame["high"] > frame["high20_prev"]) & (frame["close"] < frame["high20_prev"])
        return (
            (frame["shock_ratio"] >= p["shock_ratio_min"])
            & failed
            & (frame["oi_pct_6"] >= p["oi_change_min"])
            & (frame["funding_z_48"] >= p["funding_z_min"])
            & (frame["large_delta_ratio_50k"] >= p["large_delta_min"])
            & (frame["close_location"] <= p["close_location_max"])
        )

    out.append(Hypothesis(
        "shock_trapped_long_oi_rise_short", "SHORT", regime,
        "Aggressive buyers add OI into an upside shock but price cannot hold the ceiling, trapping late longs.",
        params, oi_rise,
    ))

    for delay in (1, 2):
        params = {
            "shock_ratio_min": 1.50,
            "confirmation_delay": float(delay),
            "flow_flip_max": -0.01,
            "close_location_max": 0.50,
        }

        def flow_flip(frame: pd.DataFrame, *, d=delay, p=params) -> pd.Series:
            setup = (
                (frame["shock_ratio"] >= p["shock_ratio_min"])
                & (frame["high"] > frame["high20_prev"])
                & (frame["close"] > frame["high20_prev"])
            )
            return (
                setup.shift(d).fillna(False)
                & (frame["close"] < frame["high20_prev"].shift(d))
                & (frame["close"] < frame["low"].shift(1))
                & (frame["flow_delta"] <= p["flow_flip_max"])
                & (frame["close_location"] <= p["close_location_max"])
            )

        out.append(Hypothesis(
            f"shock_failed_reclaim_flow_flip_d{delay}", "SHORT", regime,
            "An upside shock initially accepts above the ceiling, then fails a causal reclaim with negative flow.",
            params, flow_flip,
        ))

    params = {
        "shock_ratio_min": 1.50,
        "lookback_rejections": 6.0,
        "min_prior_rejections": 1.0,
        "flow_max": -0.005,
        "close_location_max": 0.45,
    }

    def double_rejection(frame: pd.DataFrame, p=params) -> pd.Series:
        sweep = (frame["high"] > frame["high20_prev"]) & (frame["close"] < frame["high20_prev"])
        prior = sweep.shift(1).rolling(6, min_periods=1).sum()
        return (
            (frame["shock_ratio"] >= p["shock_ratio_min"])
            & sweep
            & (prior >= p["min_prior_rejections"])
            & (frame["flow_delta"] <= p["flow_max"])
            & (frame["close_location"] <= p["close_location_max"])
        )

    out.append(Hypothesis(
        "shock_double_upper_rejection_short", "SHORT", regime,
        "The second upper rejection during a shock is sold only after prior auction failure and negative flow.",
        params, double_rejection,
    ))

    for threshold in (0.5, 1.0):
        params = {
            "shock_ratio_min": 1.50,
            "funding_z_min": threshold,
            "funding_rollover": 0.0,
            "oi_floor": 0.0,
            "close_location_max": 0.45,
        }

        def funding_rollover(frame: pd.DataFrame, *, t=threshold, p=params) -> pd.Series:
            failed = (frame["high"] > frame["high20_prev"]) & (frame["close"] < frame["high20_prev"])
            return (
                (frame["shock_ratio"] >= p["shock_ratio_min"])
                & failed
                & (frame["funding_z_48"] >= t)
                & (frame["funding_z_48"] <= frame["funding_z_48"].shift(1) + p["funding_rollover"])
                & (frame["oi_pct_6"] >= p["oi_floor"])
                & (frame["close_location"] <= p["close_location_max"])
            )

        out.append(Hypothesis(
            f"shock_funding_rollover_short_z{int(threshold * 10):02d}", "SHORT", regime,
            "Extreme positive funding rolls over at a shock upper failure while OI remains elevated.",
            params, funding_rollover,
        ))

    params = {
        "shock_ratio_min": 1.50,
        "upper_wick_ratio_min": 0.40,
        "buy_flow_bars": 3.0,
        "buy_flow_min_count": 2.0,
        "delta_flip_max": -0.005,
    }

    def buy_exhaustion(frame: pd.DataFrame, p=params) -> pd.Series:
        candle_range = frame["range"].replace(0.0, np.nan)
        upper_wick = frame["high"] - frame[["open", "close"]].max(axis=1)
        failed = (frame["high"] > frame["high20_prev"]) & (frame["close"] < frame["high20_prev"])
        buy_extreme = frame["large_delta_ratio_50k"] >= 0.01
        return (
            (frame["shock_ratio"] >= p["shock_ratio_min"])
            & failed
            & ((upper_wick / candle_range) >= p["upper_wick_ratio_min"])
            & (buy_extreme.rolling(3, min_periods=3).sum() >= p["buy_flow_min_count"])
            & (frame["flow_delta"] <= p["delta_flip_max"])
        )

    out.append(Hypothesis(
        "shock_buy_pressure_exhaustion_short", "SHORT", regime,
        "Repeated large-buy pressure exhausts into an upper wick, then aggregate flow flips negative.",
        params, buy_exhaustion,
    ))
    return out


def _scope_frames(frames: dict[str, pd.DataFrame], scope_start: pd.Timestamp, scope_mode: str) -> None:
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        if scope_mode == REGIME:
            table["regime_id"] = table["regime_id"].where(table["regime_id"].eq(REGIME), "OUT_OF_SCOPE")
        elif scope_mode == TRANSITION_REGIME:
            # Causal balance -> expansion transition.  All conditions are
            # known at the current or immediately previous closed candle.
            prior_balance = (
                (table["efficiency_96"].shift(1) <= 0.45)
                & (table["atr_rank_240"].shift(1) <= 0.80)
            )
            current_expansion = (
                (table["efficiency_96"] <= 0.45)
                & (table["atr_rank_240"] >= 0.70)
                & (table["shock_ratio"] >= 1.20)
            )
            table["regime_id"] = (prior_balance & current_expansion).map(
                lambda value: scope_mode if bool(value) else "OUT_OF_SCOPE"
            )
        else:
            raise ValueError(f"unsupported scope_mode: {scope_mode}")
        frame.attrs["_contract_regime_table"] = table


def _snapshot(frame: pd.DataFrame) -> str:
    value = pd.util.hash_pandas_object(frame[["open", "high", "low", "close", "volume"]], index=True).to_numpy()
    return hashlib.sha256(value.tobytes()).hexdigest()


def run(
    *,
    symbols: tuple[str, ...] = SYMBOLS,
    scope_days: int = SCOPE_DAYS,
    scope_mode: str = REGIME,
    families: tuple[str, ...] | None = None,
    random_runs: int = 250,
    exit_names: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    frames = _load_frames(symbols, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    for symbol, frame in frames.items():
        _attach_positioning(frame, symbol)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    if scope_mode not in {REGIME, TRANSITION_REGIME}:
        raise ValueError(f"unsupported scope_mode: {scope_mode}")
    _scope_frames(frames, scope_start, scope_mode)
    wanted = set(families or ())
    hypotheses = [h for h in _shock_hypotheses(scope_mode) if not wanted or h.family in wanted]
    if not hypotheses:
        raise ValueError("no shock hypotheses matched --family")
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
                experiment_id=f"shock_short_{hypothesis.hypothesis_id}_{exit_spec.name}",
                candidate_id=f"SHOCK_SHORT_{hypothesis.family.upper()}",
                candidate_version=REPORT_VERSION,
                sleeve="regime_short_research",
                side="SHORT",
                timeframe="1h",
                regime_id=scope_mode,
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
                "regime": scope_mode,
                "mechanism": hypothesis.mechanism,
                "params": hypothesis.params,
                "selection": "pre_registered_shock_short_mechanism_grid",
                "target_net_return_bps": 20000.0,
                "target_is_not_acceptance_gate": True,
            }
            results.append(result)
    return {
        "schema_version": REPORT_VERSION,
        "report": "SHOCK_SHORT_MECHANISM_SEARCH",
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
            "regime": scope_mode,
            "regime_policy": (
                "classifier regime_id == SIDEWAYS_SHOCK"
                if scope_mode == REGIME
                else "prior efficiency<=0.45 and atr_rank<=0.80; current efficiency<=0.45, atr_rank>=0.70, shock_ratio>=1.20"
            ),
            "classifier_labels_preserved": True,
            "families": sorted(wanted) if wanted else sorted({h.family for h in hypotheses}),
            "exits": [e.name for e in exits],
        },
        "execution_contract": {
            "profile_family": "closed_candle_next_open_10x_shock_short_v1",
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
        "hypotheses": [{"family": h.family, "hypothesis_id": h.hypothesis_id, "regime": scope_mode, "mechanism": h.mechanism, "params": h.params} for h in hypotheses],
        "results": results,
        "report_hash": canonical_hash({"results": results, "scope_end": scope_end.isoformat()}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(SYMBOLS))
    parser.add_argument("--regime", choices=[REGIME, TRANSITION_REGIME], default=REGIME)
    parser.add_argument("--family", action="append", dest="families")
    parser.add_argument("--exit", action="append", dest="exit_names")
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=250)
    parser.add_argument("--save", default="analysis/reports/shock_short_mechanism_search_v1.json")
    args = parser.parse_args()
    report = run(
        symbols=tuple(str(x).upper() for x in args.symbols),
        scope_days=max(60, int(args.scope_days)),
        scope_mode=args.regime,
        families=tuple(args.families) if args.families else None,
        random_runs=max(10, int(args.random_runs)),
        exit_names=tuple(args.exit_names) if args.exit_names else None,
    )
    path = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
