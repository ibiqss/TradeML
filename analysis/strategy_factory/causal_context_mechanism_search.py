# -*- coding: utf-8 -*-
"""Bounded, research-only long/short mechanism search with explicit context.

The families below are causal price/context stories rather than threshold
mining.  They are evaluated on the same closed-1h/next-open contract, with a
fixed 730-day scope and a separately reported final 219-day window.  Nothing
in this module writes a candidate, shadow bundle, live config or runtime state.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExitSpec,
    _non_overlapping_signal_indices,
    _signal_indices,
    replay_events,
    summarize_rows,
)


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (48, 96, 144)
FEE_BPS_PER_SIDE = 5.0
SLIPPAGE_BPS_PER_SIDE = 5.0
STRESS_EXTRA_BPS = 30.0


@dataclass(frozen=True)
class Mechanism:
    name: str
    side: str
    regime: str
    description: str
    signal: Callable[[pd.DataFrame], pd.Series]


def _finite(value: pd.Series) -> pd.Series:
    return value.replace([np.inf, -np.inf], np.nan)


def _jsonable(value):
    """Convert numpy scalars and non-finite diagnostics to JSON-safe values."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _state_entry(condition: pd.Series, cooldown: int = 24) -> pd.Series:
    state = condition.fillna(False).astype(bool)
    recent = state.shift(1).rolling(cooldown, min_periods=1).max().fillna(False)
    return state & ~recent.astype(bool)


def _families() -> tuple[Mechanism, ...]:
    """Return pre-declared mechanisms; no parameter is fit to the lockbox."""

    def long_sweep(f: pd.DataFrame) -> pd.Series:
        return (
            (f.low < f.low48_prev) & (f.close > f.low48_prev)
            & (f.close_location >= 0.60) & (f.flow_delta >= 0.0)
            & (f.peer_basket_return_24 >= -0.002)
        )

    def short_sweep(f: pd.DataFrame) -> pd.Series:
        return (
            (f.high > f.high48_prev) & (f.close < f.high48_prev)
            & (f.close_location <= 0.40) & (f.flow_delta <= 0.0)
            & (f.peer_basket_return_24 <= 0.002)
        )

    def long_compression(f: pd.DataFrame) -> pd.Series:
        return (
            (f.compression_ratio96 <= 0.85) & (f.close > f.high48_prev)
            & (f.range / f.range20_mean >= 1.05) & (f.close_location >= 0.60)
            & (f.flow_delta >= 0.0) & (f.rvol20 >= 0.90)
        )

    def short_compression(f: pd.DataFrame) -> pd.Series:
        return (
            (f.compression_ratio96 <= 0.85) & (f.close < f.low48_prev)
            & (f.range / f.range20_mean >= 1.05) & (f.close_location <= 0.40)
            & (f.flow_delta <= 0.0) & (f.rvol20 >= 0.90)
        )

    def long_pullback(f: pd.DataFrame) -> pd.Series:
        return (
            (f.ema24 > f.ema96) & (f.low <= f.ema24) & (f.close > f.ema24)
            & (f.close_location >= 0.55) & (f.flow_delta >= 0.0)
            & (f.relative_strength_24 >= -0.002)
        )

    def short_pullback(f: pd.DataFrame) -> pd.Series:
        return (
            (f.ema24 < f.ema96) & (f.high >= f.ema24) & (f.close < f.ema24)
            & (f.close_location <= 0.45) & (f.flow_delta <= 0.0)
            & (f.relative_strength_24 <= 0.002)
        )

    def long_leader(f: pd.DataFrame) -> pd.Series:
        return (
            (f.relative_strength_24 >= 0.003)
            & (f.relative_strength_24 > f.relative_strength_24.shift(1))
            & (f.peer_basket_return_24 >= 0.0) & (f.close > f.ema12)
            & (f.flow_delta >= 0.0)
        )

    def short_laggard(f: pd.DataFrame) -> pd.Series:
        return (
            (f.relative_strength_24 <= -0.003)
            & (f.relative_strength_24 < f.relative_strength_24.shift(1))
            & (f.peer_basket_return_24 <= 0.0) & (f.close < f.ema12)
            & (f.flow_delta <= 0.0)
        )

    def long_oi_flush(f: pd.DataFrame) -> pd.Series:
        return (
            (f.low < f.low48_prev) & (f.close > f.low48_prev)
            & (f.oi_pct_6 <= -0.01) & (f.funding_z_48 <= 0.0)
            & (f.close_location >= 0.60) & (f.flow_delta <= 0.0)
        )

    def short_crowding(f: pd.DataFrame) -> pd.Series:
        return (
            (f.high > f.high48_prev) & (f.close < f.high48_prev)
            & (f.oi_pct_6 >= 0.01) & (f.funding_z_48 >= 0.0)
            & (f.close_location <= 0.40) & (f.flow_delta >= 0.0)
        )

    def long_breadth(f: pd.DataFrame) -> pd.Series:
        return (
            (f.close > f.high48_prev) & (f.peer_basket_return_24 >= 0.003)
            & (f.relative_strength_24 >= 0.0) & (f.close_location >= 0.60)
            & (f.flow_delta >= 0.0)
        )

    def short_breadth(f: pd.DataFrame) -> pd.Series:
        return (
            (f.close < f.low48_prev) & (f.peer_basket_return_24 <= -0.003)
            & (f.relative_strength_24 <= 0.0) & (f.close_location <= 0.40)
            & (f.flow_delta <= 0.0)
        )

    # Each family has one explicit regime envelope.  The regime is a scope
    # condition, never a future label or a post-hoc selection rule.
    return (
        Mechanism("failed_lower_auction_flow_reclaim_long", "LONG", "SIDEWAYS_LOWVOL", "Lower failed auction reclaimed with constructive flow and peer support.", long_sweep),
        Mechanism("failed_upper_auction_flow_reject_short", "SHORT", "SIDEWAYS_LOWVOL", "Upper failed auction rejected with negative flow and peer weakness.", short_sweep),
        Mechanism("compression_acceptance_breakout_long", "LONG", "TRANSITION", "Compressed balance accepts an upside expansion with participation.", long_compression),
        Mechanism("compression_acceptance_breakdown_short", "SHORT", "TRANSITION", "Compressed balance accepts a downside expansion with participation.", short_compression),
        Mechanism("trend_pullback_reclaim_long", "LONG", "HIGH_VOL_TREND", "Directional uptrend pulls into EMA24 and reclaims with flow.", long_pullback),
        Mechanism("trend_pullback_reject_short", "SHORT", "HIGH_VOL_TREND", "Directional downtrend pulls into EMA24 and rejects with flow.", short_pullback),
        Mechanism("relative_strength_leader_long", "LONG", "TRANSITION", "Peer-relative leader improves while the basket is supportive.", long_leader),
        Mechanism("relative_strength_laggard_short", "SHORT", "TRANSITION", "Peer-relative laggard deteriorates while the basket is weak.", short_laggard),
        Mechanism("oi_funding_flush_reclaim_long", "LONG", "SIDEWAYS_SHOCK", "OI/funding flush proxy reclaims the prior floor.", long_oi_flush),
        Mechanism("oi_funding_crowding_reject_short", "SHORT", "SIDEWAYS_SHOCK", "Crowded positioning proxy rejects the prior ceiling.", short_crowding),
        Mechanism("breadth_acceptance_long", "LONG", "TRANSITION", "Coin and peer basket accept an upside break together.", long_breadth),
        Mechanism("breadth_breakdown_short", "SHORT", "TRANSITION", "Coin and peer basket accept a downside break together.", short_breadth),
    )


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="causal_context_search_closed_next_open_v1",
        timeframe="1h",
        horizon_bars=horizon,
        fee_bps_per_side=FEE_BPS_PER_SIDE,
        slippage_bps_per_side=SLIPPAGE_BPS_PER_SIDE,
        stress_bps=0.0,
        required_context=("ohlcv", "aggtrade_large_flow"),
    )


def _evaluate_one(
    mechanism: Mechanism,
    frames: dict[str, pd.DataFrame],
    scope_start: pd.Timestamp,
    scope_end: pd.Timestamp,
    lockbox_start: pd.Timestamp,
    horizon: int,
) -> dict:
    rows: list[dict] = []
    per_symbol: dict[str, dict] = {}
    profile = _profile(horizon)
    exit_spec = ExitSpec(name=f"fixed_{horizon}", horizon_bars=horizon)
    for symbol, frame in frames.items():
        raw = mechanism.signal(frame).fillna(False).astype(bool)
        regime = frame.attrs["_contract_regime_table"]["regime_id"] == mechanism.regime
        raw &= frame.index >= scope_start
        raw &= frame.index <= scope_end
        eligible = _signal_indices(frame, raw, regime, timeframe="1h")
        eligible = _non_overlapping_signal_indices(frame, eligible, horizon_bars=horizon)
        replay = replay_events(frame, eligible, side=mechanism.side, profile=profile, exit_spec=exit_spec, timeframe="1h")
        for row in replay:
            row.update({"symbol": symbol, "mechanism": mechanism.name, "regime_id": mechanism.regime})
        rows.extend(replay)
        per_symbol[symbol] = {"raw_signals": int(raw.sum()), "eligible": len(eligible), "trades": summarize_rows(replay)}
    rows.sort(key=lambda x: x["signal_time"])
    lockbox = [row for row in rows if pd.Timestamp(row["signal_time"]) >= lockbox_start]
    train = [row for row in rows if pd.Timestamp(row["signal_time"]) < lockbox_start]
    stress: list[dict] = []
    for symbol, frame in frames.items():
        raw = mechanism.signal(frame).fillna(False).astype(bool)
        regime = frame.attrs["_contract_regime_table"]["regime_id"] == mechanism.regime
        raw &= frame.index >= scope_start
        raw &= frame.index <= scope_end
        eligible = _non_overlapping_signal_indices(frame, _signal_indices(frame, raw, regime, timeframe="1h"), horizon_bars=horizon)
        stress.extend(replay_events(frame, eligible, side=mechanism.side, profile=profile, exit_spec=exit_spec, scenario="stress", stress_bps_override=STRESS_EXTRA_BPS, timeframe="1h"))
    full_s, train_s, lock_s, stress_s = map(summarize_rows, (rows, train, lockbox, stress))
    return {
        "mechanism": mechanism.name,
        "side": mechanism.side,
        "regime": mechanism.regime,
        "description": mechanism.description,
        "horizon_bars": horizon,
        "execution": {"profile_id": profile.profile_id, "fee_bps_per_side": FEE_BPS_PER_SIDE, "slippage_bps_per_side": SLIPPAGE_BPS_PER_SIDE},
        "full_730d": full_s,
        "train_pre_lockbox": train_s,
        "lockbox_219d": lock_s,
        "stress_30bps": stress_s,
        "per_symbol": per_symbol,
        "research_only": True,
        "live_promotion": False,
    }


def run(scope_days: int = 730, lockbox_days: int = 219) -> dict:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=max(180, int(scope_days)))
    lockbox_start = scope_end - pd.Timedelta(days=max(1, int(lockbox_days)))
    results: list[dict] = []
    for mechanism in _families():
        for horizon in HORIZONS:
            results.append(_evaluate_one(mechanism, frames, scope_start, scope_end, lockbox_start, horizon))
    return {
        "schema_version": "causal_context_mechanism_search_v1",
        "report": "CAUSAL_CONTEXT_MECHANISM_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "symbols": list(SYMBOLS),
        "scope": {"days": int(scope_days), "start": scope_start.isoformat(), "end": scope_end.isoformat(), "lockbox_days": int(lockbox_days), "lockbox_start": lockbox_start.isoformat()},
        "contract": {"signal": "closed 1h candle N", "entry": "next 1h open", "exit": "entry + horizon - 1", "horizons": list(HORIZONS), "stress_extra_bps": STRESS_EXTRA_BPS},
        "selection": "fixed causal families; no lockbox selection; all trials retained",
        "mechanism_count": len(_families()),
        "trial_count": len(results),
        "results": results,
        "lineage": {"data_snapshot": canonical_hash({s: str(frames[s].index.max()) for s in SYMBOLS}), "context": "historical_5m_metrics_resampled_plus_direct_context"},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--lockbox-days", type=int, default=219)
    parser.add_argument("--save", default="analysis/reports/regime_mechanism_ls_730d_219d_v1_causal_context_search.json")
    args = parser.parse_args()
    report = _jsonable(run(scope_days=max(180, args.scope_days), lockbox_days=max(1, args.lockbox_days)))
    path = ROOT / args.save
    path.parent.mkdir(parents=True, exist_ok=True)
    report["report_hash"] = canonical_hash(report)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    ranked = sorted(report["results"], key=lambda r: r["full_730d"].get("net_return_bps", -1e99), reverse=True)
    for row in ranked[:12]:
        print(row["mechanism"], row["side"], row["regime"], "H", row["horizon_bars"], "full", round(row["full_730d"].get("net_return_bps", 0.0), 1), "lock", round(row["lockbox_219d"].get("net_return_bps", 0.0), 1), "stress", round(row["stress_30bps"].get("net_return_bps", 0.0), 1), "n", row["full_730d"].get("trade_count", 0))
    print(f"Saved: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
