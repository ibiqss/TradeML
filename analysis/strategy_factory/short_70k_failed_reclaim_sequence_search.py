# -*- coding: utf-8 -*-
"""Research-only SHORT search for failed-reclaim continuation sequences.

This experiment is deliberately small and pre-registered.  It tests a new
causal story rather than adding more quantile filters to the frozen low-vol
core: a closed-candle failed auction/reclaim is followed by a lower-low
break, with negative flow and non-supportive positioning.  Signals are
evaluated with the canonical closed-candle -> next-open contract and are
never promoted to a candidate or runtime configuration.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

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
SCOPE_DAYS = 730
HORIZONS = (24, 48, 72)
# Shock has very few bars in the 730-day classifier and is reported by the
# dedicated shock labs; keep this screen focused on repeatable regimes.
REGIMES = ("ALL_CONTEXT", "SIDEWAYS_LOWVOL", "TRANSITION", "HIGH_VOL_TREND")


@dataclass(frozen=True)
class Hypothesis:
    name: str
    description: str
    signal: Callable[[pd.DataFrame], pd.Series]


def _scope(frames: dict[str, pd.DataFrame], scope_days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    return start, end


def _prep(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    # All levels below are shifted/rolling values available at the close of N.
    out["prior_low6"] = out["low"].rolling(6, min_periods=6).min().shift(1)
    out["prior_high6"] = out["high"].rolling(6, min_periods=6).max().shift(1)
    out["prior_high24"] = out["high"].rolling(24, min_periods=24).max().shift(1)
    out["prior_mid24"] = ((out["high"].rolling(24, min_periods=24).max().shift(1)) + (out["low"].rolling(24, min_periods=24).min().shift(1))) / 2.0
    out["range_expansion"] = out["range"] / out["range20_mean"].replace(0.0, pd.NA)
    out["ret3"] = out["close"].pct_change(3)
    out["ret6"] = out["close"].pct_change(6)
    out["lower_break"] = out["close"] < out["prior_low6"]
    out["upper_sweep_fail"] = (out["high"] > out["high48_prev"]) & (out["close"] < out["high48_prev"])
    out["lower_sweep_reclaim"] = (out["low"] < out["low48_prev"]) & (out["close"] > out["low48_prev"])
    out["downtrend"] = (out["ema24"] < out["ema96"]) & (out["close"] < out["ema24"])
    out["flow_negative"] = out["flow_delta"] <= -0.02
    out["flow_accelerating_down"] = out["flow_delta"] < out["flow_delta"].rolling(6, min_periods=3).mean()
    out["positioning_not_bullish"] = (out["oi_pct_6"] <= 0.01) | (out["funding_z_48"] <= 0.50)
    return out


def _families() -> tuple[Hypothesis, ...]:
    def upper_fail_lower_break(f: pd.DataFrame) -> pd.Series:
        # N-1 failed upper auction; N closes through its rejection low.
        setup = f["upper_sweep_fail"].shift(1)
        trigger = (f["close"] < f["low"].shift(1)) & f["flow_negative"] & f["positioning_not_bullish"]
        return setup & trigger

    def lower_reclaim_fail(f: pd.DataFrame) -> pd.Series:
        # N-1 lower sweep/reclaim, then N loses that reclaim and accepts below.
        setup = f["lower_sweep_reclaim"].shift(1)
        trigger = (f["close"] < f["low48_prev"]) & (f["close_location"] <= 0.45) & f["flow_negative"]
        return setup & trigger

    def breakdown_retest_reject(f: pd.DataFrame) -> pd.Series:
        # Prior close broke a six-hour floor; current candle retests from below.
        setup = (f["close"].shift(1) < f["prior_low6"].shift(1))
        trigger = (f["high"] >= f["prior_low6"]) & (f["close"] < f["prior_low6"]) & f["flow_negative"] & (f["close_location"] <= 0.45)
        return setup & trigger

    def failed_reclaim_with_accel(f: pd.DataFrame) -> pd.Series:
        setup = f["upper_sweep_fail"].shift(1) | (f["close"].shift(1) < f["low48_prev"].shift(1))
        trigger = (f["close"] < f["low"].shift(1)) & f["flow_accelerating_down"] & (f["close_location"] <= 0.50)
        return setup & trigger

    def midline_rejection_after_upper(f: pd.DataFrame) -> pd.Series:
        setup = (f["close"].shift(1) > f["prior_mid24"].shift(1)) & (f["high"].shift(1) >= f["prior_high24"].shift(1))
        trigger = (f["close"] < f["prior_mid24"]) & f["flow_negative"] & (f["ret3"] <= 0.0)
        return setup & trigger

    def downtrend_ema_retest_failure(f: pd.DataFrame) -> pd.Series:
        setup = f["downtrend"].shift(1) & (f["high"].shift(1) >= f["ema24"].shift(1))
        trigger = f["downtrend"] & f["flow_negative"] & (f["close_location"] <= 0.45) & f["positioning_not_bullish"]
        return setup & trigger

    return (
        Hypothesis("upper_fail_lower_break", "Failed upper auction followed by a lower-low break with negative flow/OI context.", upper_fail_lower_break),
        Hypothesis("lower_reclaim_failure", "Lower liquidity sweep/reclaim fails on the next candle and accepts below the range floor.", lower_reclaim_fail),
        Hypothesis("breakdown_retest_reject", "A fresh local floor break is retested from below and rejected.", breakdown_retest_reject),
        Hypothesis("failed_reclaim_flow_acceleration", "Failed reclaim followed by a lower-low break while flow accelerates down.", failed_reclaim_with_accel),
        Hypothesis("midline_rejection_after_upper", "Upper-half extension loses the rolling balance midpoint with negative flow.", midline_rejection_after_upper),
        Hypothesis("downtrend_ema_retest_failure", "Downtrend EMA24 retest rejects with negative flow and non-bullish positioning.", downtrend_ema_retest_failure),
    )


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_short_failed_reclaim_h{horizon}_v1",
        timeframe="1h",
        horizon_bars=horizon,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 20) -> dict[str, Any]:
    base = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _prep(frame) for symbol, frame in base.items()}
    scope_start, scope_end = _scope(frames, scope_days)
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "features": "flow_oi_funding_failed_reclaim_v1"} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    for family in _families():
        for regime in REGIMES:
            for horizon in HORIZONS:
                spec = ExperimentSpec(
                    experiment_id=f"short_70k_failed_reclaim_{family.name}_{regime.lower()}_h{horizon}",
                    candidate_id="SHORT_70K_FAILED_RECLAIM_SEQUENCE_RESEARCH",
                    candidate_version="short_70k_failed_reclaim_sequence_v1",
                    sleeve="regime_short_research",
                    side="SHORT",
                    timeframe="1h",
                    regime_id=regime,
                    symbols=SYMBOLS,
                    execution_profile=_profile(horizon),
                    exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                    data_snapshot_id=data_snapshot,
                    context_snapshot_id=context_snapshot,
                    holdout_days=max(1, int(round(scope_days * 0.30))),
                    random_runs=max(10, int(random_runs)),
                )
                signals = {symbol: family.signal(frame).fillna(False).astype(bool) for symbol, frame in frames.items()}
                result = evaluate_experiment(frames, signals, spec)
                result["mechanism_research"] = {
                    "family": family.name,
                    "description": family.description,
                    "regime": regime,
                    "horizon_bars": horizon,
                    "selection": "pre_registered_failed_reclaim_sequence",
                    "scope_start": scope_start.isoformat(),
                    "scope_end": scope_end.isoformat(),
                    "target_net_return_bps": 70000.0,
                    "target_is_not_acceptance_gate": True,
                }
                results.append(result)
    ranked = sorted(results, key=lambda r: float(r.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18), reverse=True)
    return {
        "schema_version": "short_70k_failed_reclaim_sequence_search_v1",
        "report": "SHORT_70K_FAILED_RECLAIM_SEQUENCE_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat()},
        "families": [{"name": h.name, "description": h.description} for h in _families()],
        "results": results,
        "top_results": ranked[:20],
        "report_hash": canonical_hash(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=10)
    parser.add_argument("--save", default="analysis/reports/short_70k_failed_reclaim_sequence_search_1h_730d_20260831.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | experiments={len(report['results'])}")
    for result in report["top_results"][:15]:
        full = result.get("pooled", {}).get("full", {})
        hold = result.get("pooled", {}).get("holdout", {})
        mr = result.get("mechanism_research", {})
        print(mr.get("family"), mr.get("regime"), mr.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), "hold", round(float(hold.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
