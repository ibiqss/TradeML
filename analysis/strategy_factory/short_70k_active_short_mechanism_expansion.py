# -*- coding: utf-8 -*-
"""Research-only expansion of the active two-regime SHORT mechanism set.

The canonical program targets SIDEWAYS_LOWVOL and TRANSITION.  This module
adds a small, pre-registered set of price-action/context hypotheses that are
not a copy of the existing ranker or upper-auction family.  Selection remains
pooled and train-only, while the shared evaluator supplies the contract,
latency, random, walk-forward, stress and Monte Carlo controls.

No candidate, runtime configuration or shadow bundle is written by this file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.short_70k_three_coin_regime_mechanism_search import (
    Mechanism,
    SCOPE_DAYS,
    _mechanisms,
    run as _base_run,
)
from analysis.strategy_factory.research_experiment import save_report


def _expanded_mechanisms() -> tuple[Mechanism, ...]:
    """Return the original families plus causal context/price-action ideas.

    Thresholds are fixed before replay.  Every feature is read from the
    closed signal candle; ``shift`` is used only for prior-candle context.
    """

    def upper_buyer_trap_rejection(f):
        prior_buy = (f["taker_buy_ratio"].shift(1) >= 0.54) & (
            f["large_delta_ratio_50k"].shift(1) >= 0.0
        )
        sweep_failure = (
            (f["high"] > f["prior_high24_research"])
            & (f["close"] < f["prior_high24_research"])
            & (f["close_loc_research"] <= 0.50)
        )
        return (
            prior_buy
            & sweep_failure
            & (f["flow_research"] <= 0.0)
            & (f["flow_z24_research"] <= f["flow_z24_research"].shift(1))
            & (f["oi6_research"] >= -0.01)
        )

    def upper_buy_exhaustion_rollover(f):
        return (
            (f["return24_research"] >= 0.004)
            & (f["high"] > f["prior_high12_research"])
            & (f["close"] < f["ema12_research"])
            & (f["close_loc_research"] <= 0.45)
            & (f["flow_z24_research"] <= 0.0)
            & (f["relative24_research"] >= 0.0)
        )

    def crowded_long_rollover(f):
        return (
            (f["funding_z_48"] >= 0.50)
            & (f["oi6_research"] >= 0.0)
            & (f["return6_research"] <= -0.002)
            & (f["close"] < f["ema12_research"])
            & (f["flow_research"] <= 0.0)
        )

    def relative_leader_failure(f):
        return (
            (f["relative24_research"] >= 0.004)
            & (f["peer24_research"] >= 0.0)
            & (f["relative24_research"].diff(3) < 0.0)
            & (f["return6_research"] <= -0.002)
            & (f["close"] < f["prior_low12_research"])
            & (f["close_loc_research"] <= 0.50)
        )

    def transition_retest_rejection(f):
        return (
            (f["ema24_research"] < f["ema96"])
            & (f["high"] >= f["ema24_research"])
            & (f["close"] < f["ema24_research"])
            & (f["close"] < f["low"].shift(1))
            & (f["return6_research"] <= 0.0)
            & (f["flow_research"] <= 0.0)
        )

    def displacement_acceptance(f):
        return (
            (f["shock_ratio_research"] >= 1.10)
            & (f["range_ratio_research"] >= 1.10)
            & (f["close"] < f["low20_prev"])
            & (f["close_loc_research"] <= 0.50)
            & (f["return24_research"] <= -0.002)
            & (f["flow_z24_research"] <= 0.0)
        )

    def volatility_expansion_failure(f):
        return (
            (f["atr_rank_research"] >= 0.40)
            & (f["range_ratio_research"] >= 1.20)
            & (f["z48"] >= 0.75)
            & (f["close"] < f["ema12_research"])
            & (f["flow_research"] <= 0.0)
        )

    additions = (
        Mechanism(
            "upper_buyer_trap_rejection",
            "Prior-candle buyer aggression sweeps the upper range, then closes back below it with flow rollover.",
            upper_buyer_trap_rejection,
        ),
        Mechanism(
            "upper_buy_exhaustion_rollover",
            "A positive rally makes a fresh local high but loses EMA12 with weak close and deteriorating flow.",
            upper_buy_exhaustion_rollover,
        ),
        Mechanism(
            "crowded_long_rollover",
            "Positive funding and OI build are followed by short-term downside acceptance and negative flow.",
            crowded_long_rollover,
        ),
        Mechanism(
            "relative_leader_failure",
            "Relative leader strength rolls over and breaks a local floor while peers are not falling.",
            relative_leader_failure,
        ),
        Mechanism(
            "transition_retest_rejection",
            "In a falling transition, an EMA24 retest fails and the next close loses the prior low.",
            transition_retest_rejection,
        ),
        Mechanism(
            "displacement_acceptance",
            "An expanded shock candle accepts below a local floor with negative short-term context.",
            displacement_acceptance,
        ),
        Mechanism(
            "volatility_expansion_failure",
            "Upper extension expands in volatility but cannot hold EMA12 and flow is non-positive.",
            volatility_expansion_failure,
        ),
    )
    # Keep the baseline families in the same run so the new evidence can be
    # compared without changing the evaluator or data anchor.
    return tuple(_mechanisms()) + additions


def run(*, scope_days: int = SCOPE_DAYS, top_per_regime: int = 5, random_runs: int = 100):
    report = _base_run(
        scope_days=max(60, int(scope_days)),
        top_per_regime=max(1, int(top_per_regime)),
        random_runs=max(10, int(random_runs)),
        mechanism_set=_expanded_mechanisms(),
    )
    report["schema_version"] = "short_70k_active_short_mechanism_expansion_v1"
    report["report"] = "SHORT_70K_ACTIVE_SHORT_MECHANISM_EXPANSION"
    report["search_policy"]["expansion"] = "original_families_plus_seven_pre_registered_context_price_action_families"
    report["report_hash"] = canonical_hash(
        {
            "selected_by_regime": report["selected_by_regime"],
            "canonical_status": [
                (
                    item.get("status"),
                    item.get("mechanism_research", {}).get("family"),
                    item.get("mechanism_research", {}).get("regime"),
                )
                for item in report["canonical_validation"]
            ],
        }
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--top-per-regime", type=int, default=5)
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument(
        "--save",
        default="analysis/reports/short_70k_active_short_mechanism_expansion_1h_730d_20260902.json",
    )
    args = parser.parse_args()
    report = run(
        scope_days=args.scope_days,
        top_per_regime=args.top_per_regime,
        random_runs=args.random_runs,
    )
    path = save_report(report, args.save)
    print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for regime, item in report["selected_by_regime"].items():
        print(
            regime,
            item.get("mechanism"),
            item.get("horizon_bars"),
            item.get("full", {}).get("trades"),
            round(float(item.get("full", {}).get("net_bps") or 0.0), 1),
            "hold",
            round(float(item.get("holdout", {}).get("net_bps") or 0.0), 1),
        )
    for result in report["canonical_validation"]:
        full = result.get("pooled", {}).get("full", {})
        mr = result.get("mechanism_research", {})
        print(
            "canonical",
            mr.get("regime"),
            mr.get("family"),
            mr.get("horizon_bars"),
            full.get("trade_count"),
            round(float(full.get("net_return_bps") or 0.0), 1),
            result.get("status"),
        )


if __name__ == "__main__":
    main()
