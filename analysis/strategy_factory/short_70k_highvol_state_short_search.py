# -*- coding: utf-8 -*-
"""Research-only state-entry SHORT search for the high-volatility regime.

The strict high-volatility downside-break lab produced too few events because
it required a very specific break candle.  This module tests a small,
pre-registered *state-entry* family instead: a high-volatility directional
state is entered once, then the canonical next-open/fixed-horizon evaluator
owns all overlap, latency, cost and control accounting.  It is evidence only;
it never creates a candidate, bundle, active config or order.
"""

from __future__ import annotations

import argparse
import sys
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
HORIZONS = (48, 72, 96, 120, 144, 168, 240)
SCOPE_DAYS = 1800
REGIME = "HIGH_VOL_TREND"


def _state_entry(condition: pd.Series, cooldown_bars: int = 24) -> pd.Series:
    value = condition.fillna(False).astype(bool)
    recent = value.shift(1).rolling(int(cooldown_bars), min_periods=1).max().fillna(False)
    return value & ~recent.astype(bool)


def _mechanisms(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Return causal state-entry hypotheses before regime masking.

    All columns are closed-candle features already built by ``_load_frames``;
    no future bar is used to create a signal.  Thresholds are deliberately
    coarse and fixed before replay rather than selected from the output.
    """

    flow = pd.to_numeric(frame["flow_delta"], errors="coerce")
    hv_mask = frame.attrs.get("_contract_regime_table", pd.DataFrame(index=frame.index)).get("regime_id", pd.Series(index=frame.index, dtype=object)).eq(REGIME)
    downtrend = (frame["ema24"] < frame["ema96"]) & (frame["close"] < frame["ema24"])
    # A persistent directional state can contain many candles.  Emit only its
    # causal start so a 120-bar horizon does not manufacture overlapping bets.
    downtrend_state = _state_entry(downtrend & (frame["return24"] < 0.0) & (flow <= 0.0), 24)
    floor_break = (
        downtrend
        & (frame["close"] < frame["low48_prev"])
        & (frame["close_location"] <= 0.45)
        & (frame["return24"] <= -0.003)
        & (flow <= 0.0)
    )
    retest_failure = (
        downtrend
        & (frame["high"] >= frame["ema24"])
        & (frame["close"] < frame["ema24"])
        & (frame["close_location"] <= 0.45)
        & (flow <= 0.0)
        & (pd.to_numeric(frame["oi_pct_6"], errors="coerce") <= 0.02)
    )
    relative_weakness = _state_entry(
        downtrend
        & (pd.to_numeric(frame["relative_strength_24"], errors="coerce") <= -0.003)
        & (frame["relative_strength_24"] < frame["relative_strength_24"].shift(1))
        & (flow <= 0.0),
        24,
    )
    lower_high_break = (
        downtrend
        & (frame["high"] < frame["high"].shift(1))
        & (frame["close"] < frame["low48_prev"])
        & (frame["close_location"] <= 0.45)
        & (flow <= 0.0)
    )
    # High-volatility states are not always bearish: many of them are upward
    # expansions that eventually exhaust.  These reversal hypotheses are
    # intentionally separate from downside continuation and require a closed
    # candle to reject the prior upper range before entering SHORT.
    upper_exhaustion_reversal = _state_entry(
        (frame["close"] > frame["ema24"])
        & (frame["z48"] >= 0.75)
        & (frame["high"] > frame["high48_prev"])
        & (frame["close_location"] <= 0.45)
        & (flow <= 0.0),
        24,
    )
    buy_climax_rollover = _state_entry(
        (frame["close"] > frame["ema24"])
        & (frame["high"] > frame["high48_prev"])
        & (frame["close_location"] <= 0.50)
        & (frame["agg_large_buy_quote_50k"] > frame["large_buy_p95_240"])
        & (frame["large_delta_ratio_50k"] > 0.02)
        & (flow <= 0.0),
        24,
    )
    failed_upper_acceptance = (
        (frame["high"] > frame["high48_prev"])
        & (frame["close"] < frame["high48_prev"])
        & (frame["close_location"] <= 0.40)
        & (frame["flow_z48"] <= -0.25)
        & (pd.to_numeric(frame["oi_pct_6"], errors="coerce") >= 0.0)
    )
    expansion_reversal = _state_entry(
        (frame["z48"] >= 1.0)
        & (frame["shock_ratio"] >= 1.20)
        & (frame["close_location"] <= 0.45)
        & (flow <= -0.01),
        24,
    )
    # The regime-aware state entry is distinct from the generic state entry:
    # it starts counting only when the causal classifier itself enters the
    # high-vol label.  This avoids losing a whole trend segment whose
    # downtrend began before the volatility regime switched.
    highvol_downtrend_state_entry = _state_entry(
        hv_mask & downtrend & (frame["return24"] < 0.0) & (flow <= 0.0),
        24,
    )
    highvol_downtrend_bars = hv_mask & downtrend & (frame["return24"] < 0.0) & (flow <= 0.0)
    highvol_ema_below_bars = hv_mask & (frame["ema24"] < frame["ema96"]) & (frame["close"] < frame["ema24"])
    highvol_relative_weakness_bars = hv_mask & (frame["relative_strength_24"] < 0.0) & downtrend
    return {
        "downtrend_state_entry": downtrend_state,
        "downtrend_floor_break": floor_break,
        "ema_retest_failure": retest_failure,
        "relative_weakness_state_entry": relative_weakness,
        "lower_high_break": lower_high_break,
        "upper_exhaustion_reversal": upper_exhaustion_reversal,
        "buy_climax_rollover": buy_climax_rollover,
        "failed_upper_acceptance": failed_upper_acceptance,
        "expansion_reversal": expansion_reversal,
        "highvol_downtrend_state_entry": highvol_downtrend_state_entry,
        "highvol_downtrend_bars": highvol_downtrend_bars,
        "highvol_ema_below_bars": highvol_ema_below_bars,
        "highvol_relative_weakness_bars": highvol_relative_weakness_bars,
    }


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_highvol_state_short_h{horizon}_v1",
        timeframe="1h",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 1000, mechanisms: tuple[str, ...] | None = None) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    holdout_days = max(1, int(round(scope_days * 0.30)))
    data_snapshot = canonical_hash({symbol: {"rows": len(frame), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()} for symbol, frame in frames.items()})
    context_snapshot = canonical_hash({symbol: {"oi_source": frame.attrs.get("oi_source", "unknown"), "required": ["ohlcv", "aggtrade_large_flow", "oi", "funding"]} for symbol, frame in frames.items()})
    wanted = set(mechanisms or _mechanisms(next(iter(frames.values()))).keys())
    unknown = sorted(wanted.difference(_mechanisms(next(iter(frames.values()))).keys()))
    if unknown:
        raise ValueError(f"unknown mechanism(s): {', '.join(unknown)}")
    results: list[dict[str, Any]] = []
    signal_counts: dict[str, dict[str, int]] = {}
    for name in sorted(wanted):
        signal_counts[name] = {}
        for horizon in HORIZONS:
            signals: dict[str, pd.Series] = {}
            for symbol, frame in frames.items():
                signal = _mechanisms(frame)[name].fillna(False).astype(bool)
                signal &= (frame.index >= scope_start) & (frame.index <= scope_end)
                signals[symbol] = signal
                signal_counts[name][symbol] = int(signal.sum())
            spec = ExperimentSpec(
                experiment_id=f"short_70k_highvol_state_{name}_h{horizon}",
                candidate_id="SHORT_70K_HIGHVOL_STATE_SHORT_RESEARCH",
                candidate_version="short_70k_highvol_state_short_v1",
                sleeve="high_vol_short_research",
                side="SHORT",
                timeframe="1h",
                regime_id=REGIME,
                symbols=SYMBOLS,
                execution_profile=_profile(horizon),
                exit_spec=ExitSpec(f"fixed_{horizon}", int(horizon)),
                data_snapshot_id=data_snapshot,
                context_snapshot_id=context_snapshot,
                holdout_days=holdout_days,
                random_runs=max(10, int(random_runs)),
            )
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {
                "family": name,
                "regime": REGIME,
                "horizon_bars": int(horizon),
                "selection": "pre_registered_state_entry_grid_no_posthoc_thresholds",
                "signal_counts": signal_counts[name],
                "target_net_return_bps": 70000.0,
                "target_is_not_acceptance_gate": True,
            }
            results.append(result)
    return {
        "schema_version": "short_70k_highvol_state_short_search_v1",
        "report": "SHORT_70K_HIGHVOL_STATE_SHORT_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {
            "timeframe": "1h",
            "scope_days": int(scope_days),
            "scope_start": scope_start.isoformat(),
            "scope_end": scope_end.isoformat(),
            "holdout_days": holdout_days,
            "regime": REGIME,
        },
        "mechanisms": sorted(wanted),
        "horizons": list(HORIZONS),
        "results": results,
        "target": {"net_return_bps": 70000.0, "meaning": "research target, not acceptance gate"},
        "report_hash": canonical_hash(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=1000)
    parser.add_argument("--mechanism", action="append", dest="mechanisms")
    parser.add_argument("--save", default="analysis/reports/short_70k_highvol_state_short_search_1h_1800d_20260902.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), mechanisms=tuple(args.mechanisms) if args.mechanisms else None)
    path = save_report(report, args.save)
    print(f"Saved: {path} | experiments={len(report['results'])}")
    for result in sorted(report["results"], key=lambda item: float(item.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18), reverse=True):
        full = result.get("pooled", {}).get("full", {})
        mr = result.get("mechanism_research", {})
        print(mr.get("family"), mr.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
