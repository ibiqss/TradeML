# -*- coding: utf-8 -*-
"""Research-only SHORT search for bearish continuation price-action paths.

This lab tests a different causal story from upper-auction/reversion and
low-vol persistence: a downside impulse creates a weak counter-trend pause or
retest, then price accepts below that pause and continuation resumes.  All
features are measured on the closed signal candle and the contract enters at
the following open.  The module is deliberately research-only; it never
creates a candidate, shadow bundle, active config or live order.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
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
HORIZONS = (12, 24, 48)
REGIMES = ("ALL_CONTEXT", "HIGH_VOL_TREND", "TREND_ENVELOPE", "TRANSITION", "SIDEWAYS_LOWVOL")


@dataclass(frozen=True)
class Hypothesis:
    name: str
    description: str
    signal: Callable[[pd.DataFrame], pd.Series]


def _scope(frames: dict[str, pd.DataFrame], scope_days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    return end - pd.Timedelta(days=int(scope_days)), end


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)


def _prep(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["ret3"] = out["close"].pct_change(3)
    out["ret6"] = out["close"].pct_change(6)
    out["ret12"] = out["close"].pct_change(12)
    out["ret24"] = out["close"].pct_change(24)
    out["prior_low3"] = out["low"].rolling(3, min_periods=3).min().shift(1)
    out["prior_low6"] = out["low"].rolling(6, min_periods=6).min().shift(1)
    out["prior_low12"] = out["low"].rolling(12, min_periods=12).min().shift(1)
    out["prior_high6"] = out["high"].rolling(6, min_periods=6).max().shift(1)
    out["prior_high12"] = out["high"].rolling(12, min_periods=12).max().shift(1)
    out["atr_ratio"] = _safe_div(out["range"], out["range20_mean"].shift(1))
    out["range_compression6"] = _safe_div(
        out["high"].rolling(6, min_periods=6).max().shift(1)
        - out["low"].rolling(6, min_periods=6).min().shift(1),
        out["atr14"].shift(1),
    )
    out["ema12_slope"] = out["ema12"].pct_change(3)
    out["ema24_slope"] = out["ema24"].pct_change(6)
    out["flow_mean6_prev"] = out["flow_delta"].shift(1).rolling(6, min_periods=3).mean()
    out["flow_z24"] = _safe_div(
        out["flow_delta"] - out["flow_delta"].rolling(24, min_periods=12).mean(),
        out["flow_delta"].rolling(24, min_periods=12).std(),
    )
    out["negative_flow"] = (out["flow_delta"] <= -0.015) | (out["flow_z24"] <= -0.75)
    out["downtrend"] = (out["ema24"] < out["ema96"]) & (out["ema24_slope"] < 0.0)
    out["oi_not_rising"] = out["oi_pct_6"].fillna(0.0) <= 0.02
    return out


def _families() -> tuple[Hypothesis, ...]:
    def bear_flag_break(f: pd.DataFrame) -> pd.Series:
        # A downside impulse, then a modest counter-trend flag, followed by a
        # close below the flag floor.  The impulse and flag windows are fully
        # prior to the closed signal candle.
        impulse = (f["ret6"].shift(3) <= -0.008) & (f["downtrend"].shift(3))
        flag_rally = f["close"].shift(1) / f["low"].rolling(6, min_periods=6).min().shift(2) - 1.0
        flag_pause = (flag_rally >= 0.002) & (flag_rally <= 0.025)
        break_floor = (f["close"] < f["prior_low3"]) & (f["close_location"] <= 0.45)
        return impulse & flag_pause & break_floor & f["negative_flow"]

    def lower_high_sequence(f: pd.DataFrame) -> pd.Series:
        lower_highs = (f["high"].shift(1) < f["high"].shift(2)) & (f["high"].shift(2) < f["high"].shift(3))
        floor_break = (f["close"] < f["prior_low6"]) & (f["ret3"] <= -0.001)
        return f["downtrend"] & lower_highs & floor_break & f["negative_flow"] & f["oi_not_rising"]

    def retest_rejection(f: pd.DataFrame) -> pd.Series:
        # Price broke the prior 12h floor, retraced into the broken area, and
        # now closes back below it.  The level is shifted to exclude N.
        broken = f["close"].shift(2) < f["prior_low12"].shift(2)
        retest = (f["high"].shift(1) >= f["prior_low12"].shift(1)) & (f["close"].shift(1) <= f["prior_high6"].shift(1))
        reject = (f["close"] < f["prior_low12"]) & (f["close_location"] <= 0.45)
        return broken & retest & reject & f["negative_flow"]

    def compression_break(f: pd.DataFrame) -> pd.Series:
        compressed = f["range_compression6"] <= 2.5
        expansion = (f["atr_ratio"] >= 1.15) & (f["close"] < f["prior_low6"])
        return compressed & expansion & f["downtrend"] & f["negative_flow"]

    def bearish_engulf_after_rally(f: pd.DataFrame) -> pd.Series:
        rally = (f["ret3"].shift(1) >= 0.003) & (f["close"].shift(1) > f["ema24"].shift(1))
        engulf = (f["open"] >= f["close"].shift(1)) & (f["close"] < f["low"].shift(1))
        return rally & engulf & (f["close_location"] <= 0.35) & f["negative_flow"]

    def ema_retest_failure(f: pd.DataFrame) -> pd.Series:
        retest = (f["high"].shift(1) >= f["ema24"].shift(1)) & (f["close"].shift(1) <= f["ema24"].shift(1) * 1.01)
        reject = (f["close"] < f["low"].shift(1)) & (f["close"] < f["ema24"]) & (f["ret3"] <= 0.0)
        return f["downtrend"] & retest & reject & f["negative_flow"] & f["oi_not_rising"]

    return (
        Hypothesis("bear_flag_break", "Downside impulse, weak counter-trend flag, then a causal floor break.", bear_flag_break),
        Hypothesis("lower_high_sequence_break", "Three-bar lower-high sequence followed by a six-hour floor break.", lower_high_sequence),
        Hypothesis("breakdown_retest_rejection", "Fresh floor breakdown retested from below and rejected on negative flow.", retest_rejection),
        Hypothesis("compression_breakdown", "Short compression after a downtrend followed by range expansion through the floor.", compression_break),
        Hypothesis("bearish_engulf_after_rally", "Counter-trend rally is engulfed by a weak-close bearish candle.", bearish_engulf_after_rally),
        Hypothesis("ema_retest_failure", "Downtrend EMA24 retest fails with a lower close and non-rising OI.", ema_retest_failure),
    )


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_short_bear_flag_h{horizon}_v1",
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
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "features": "bear_flag_continuation_v1"} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    families = _families()
    for family in families:
        signals = {symbol: family.signal(frame).fillna(False).astype(bool) for symbol, frame in frames.items()}
        for regime in REGIMES:
            for horizon in HORIZONS:
                spec = ExperimentSpec(
                    experiment_id=f"short_70k_bear_flag_{family.name}_{regime.lower()}_h{horizon}",
                    candidate_id="SHORT_70K_BEAR_FLAG_CONTINUATION_RESEARCH",
                    candidate_version="short_70k_bear_flag_continuation_v1",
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
                result = evaluate_experiment(frames, signals, spec)
                result["mechanism_research"] = {
                    "family": family.name,
                    "description": family.description,
                    "regime": regime,
                    "horizon_bars": horizon,
                    "selection": "pre_registered_bear_flag_price_action_sequence",
                    "scope_start": scope_start.isoformat(),
                    "scope_end": scope_end.isoformat(),
                    "target_net_return_bps": 70000.0,
                    "target_is_not_acceptance_gate": True,
                }
                results.append(result)
    ranked = sorted(results, key=lambda r: float(r.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18), reverse=True)
    return {
        "schema_version": "short_70k_bear_flag_continuation_search_v1",
        "report": "SHORT_70K_BEAR_FLAG_CONTINUATION_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat()},
        "families": [{"name": h.name, "description": h.description} for h in families],
        "results": results,
        "top_results": ranked[:20],
        "report_hash": canonical_hash(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=10)
    parser.add_argument("--save", default="analysis/reports/short_70k_bear_flag_continuation_search_1h_730d_20260831.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | experiments={len(report['results'])}")
    for result in report["top_results"][:20]:
        full = result.get("pooled", {}).get("full", {})
        hold = result.get("pooled", {}).get("holdout", {})
        mr = result.get("mechanism_research", {})
        print(mr.get("family"), mr.get("regime"), mr.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), "hold", round(float(hold.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
