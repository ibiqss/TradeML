# -*- coding: utf-8 -*-
"""Causal 1h trend setup with 5m breakout/continuation timing research.

The previous closed 1h candle supplies a directional setup and reference
level.  Only the following hour's 5m candles may trigger an entry.  This lab
exists specifically to test whether the apparent 1h timing edge survives when
the trigger is moved to an executable lower-timeframe event.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ in {None, ""}:  # pragma: no cover - CLI path bootstrap
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.alpha_features import build_cross_asset_frames
from analysis.strategy_factory.liquidity_reversal_edge_lab import _json_safe, _s, prepare_frame
from analysis.strategy_factory.one_hour_setup_5m_timing_lab import (
    SYMBOLS,
    _bar_absorption,
    _flow_confirm,
    _first_signal_per_hour,
    merge_closed_hour_context,
    score,
)
from analysis.strategy_factory.research_window import PRIMARY_LOOKBACK_DAYS, resolve_research_window


HORIZON_HOURS = (4, 8, 12, 16, 24)
DEFAULT_RANDOM_RUNS = 50
DEFAULT_MONTE_CARLO_RUNS = 100


def _trend_setup(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    ready = frame[["ctx_prior_low_20", "ctx_prior_high_20", "ctx_atr_14", "ctx_close", "ctx_ema_50"]].notna().all(axis=1)
    loc = _s(frame, "close_location_pct")
    close = _s(frame, "close")
    prior_close = _s(frame, "ctx_close")
    high = _s(frame, "high")
    low = _s(frame, "low")
    atr = _s(frame, "ctx_atr_14").replace(0.0, np.nan)
    slope = _s(frame, "ctx_ema_50_slope_12_pct")
    near_high = ((frame["ctx_prior_high_20"] - prior_close) / atr).between(0.0, 1.50)
    near_low = ((prior_close - frame["ctx_prior_low_20"]) / atr).between(0.0, 1.50)
    long_setup = ready & prior_close.le(frame["ctx_prior_high_20"]) & near_high & prior_close.gt(frame["ctx_ema_50"]) & slope.ge(0.0)
    short_setup = ready & prior_close.ge(frame["ctx_prior_low_20"]) & near_low & prior_close.lt(frame["ctx_ema_50"]) & slope.le(0.0)
    long_break = long_setup & high.gt(frame["ctx_prior_high_20"]) & close.gt(frame["ctx_prior_high_20"]) & loc.ge(0.55)
    short_break = short_setup & low.lt(frame["ctx_prior_low_20"]) & close.lt(frame["ctx_prior_low_20"]) & loc.le(0.45)
    return _first_signal_per_hour(long_break), _first_signal_per_hour(short_break)


def _trend_flow(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    base_long, base_short = _trend_setup(frame)
    flow_long, flow_short = _flow_confirm(frame)
    return base_long & flow_long, base_short & flow_short


def _trend_impulse(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    base_long, base_short = _trend_setup(frame)
    rvol = _s(frame, "rvol_20")
    expansion = _s(frame, "range_expansion_ratio")
    loc = _s(frame, "close_location_pct")
    return base_long & rvol.ge(1.10) & expansion.ge(1.05) & loc.ge(0.65), base_short & rvol.ge(1.10) & expansion.ge(1.05) & loc.le(0.35)


def _trend_pullback_reclaim(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    ready = frame[["ctx_prior_low_20", "ctx_prior_high_20", "ctx_atr_14", "ctx_close", "ctx_ema_50"]].notna().all(axis=1)
    close = _s(frame, "close")
    high = _s(frame, "high")
    low = _s(frame, "low")
    loc = _s(frame, "close_location_pct")
    slope = _s(frame, "ctx_ema_50_slope_12_pct")
    prior_close = _s(frame, "ctx_close")
    atr = _s(frame, "ctx_atr_14").replace(0.0, np.nan)
    long_setup = ready & prior_close.le(frame["ctx_prior_high_20"]) & ((frame["ctx_prior_high_20"] - prior_close) / atr).between(0.0, 1.50) & prior_close.gt(frame["ctx_ema_50"]) & slope.ge(0.0)
    short_setup = ready & prior_close.ge(frame["ctx_prior_low_20"]) & ((prior_close - frame["ctx_prior_low_20"]) / atr).between(0.0, 1.50) & prior_close.lt(frame["ctx_ema_50"]) & slope.le(0.0)
    hour = frame.index.floor("h")
    above = (close > frame["ctx_prior_high_20"]).fillna(False)
    below = (close < frame["ctx_prior_low_20"]).fillna(False)
    above_seen = above.groupby(hour).cumsum().sub(above.astype(int)).gt(0)
    below_seen = below.groupby(hour).cumsum().sub(below.astype(int)).gt(0)
    long_reclaim = long_setup & above_seen & low.le(frame["ctx_prior_high_20"]) & close.gt(frame["ctx_prior_high_20"]) & loc.ge(0.55)
    short_reclaim = short_setup & below_seen & high.ge(frame["ctx_prior_low_20"]) & close.lt(frame["ctx_prior_low_20"]) & loc.le(0.45)
    return _first_signal_per_hour(long_reclaim), _first_signal_per_hour(short_reclaim)


def _trend_relative(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    base_long, base_short = _trend_setup(frame)
    relative = _s(frame, "ctx_relative_strength_24")
    basket = _s(frame, "ctx_peer_basket_return_24")
    return base_long & relative.gt(0.0) & basket.gt(0.0), base_short & relative.lt(0.0) & basket.lt(0.0)


def _trend_two_evidence(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    base_long, base_short = _trend_setup(frame)
    flow_long, flow_short = _trend_flow(frame)
    impulse_long, impulse_short = _trend_impulse(frame)
    relative_long, relative_short = _trend_relative(frame)
    long_count = pd.DataFrame({"flow": flow_long, "impulse": impulse_long, "relative": relative_long}, index=frame.index).sum(axis=1)
    short_count = pd.DataFrame({"flow": flow_short, "impulse": impulse_short, "relative": relative_short}, index=frame.index).sum(axis=1)
    return base_long & long_count.ge(2), base_short & short_count.ge(2)


VARIANTS = (
    ("one_hour_setup_5m_breakout_v1", "previous closed 1h trend setup with first 5m level acceptance", "5m breakout acceptance", _trend_setup),
    ("one_hour_setup_5m_breakout_flow_v1", "5m breakout accepted with immediate taker flow", "breakout plus delta sign", _trend_flow),
    ("one_hour_setup_5m_breakout_impulse_v1", "5m breakout accepted with participation and displacement", "breakout plus rvol and range expansion", _trend_impulse),
    ("one_hour_setup_5m_pullback_reclaim_v1", "5m breakout followed by a same-hour retest and reclaim", "same-hour pullback/reclaim", _trend_pullback_reclaim),
    ("one_hour_setup_5m_breakout_relative_v1", "breakout aligns with peer-relative leadership", "breakout plus relative strength and basket direction", _trend_relative),
    ("one_hour_setup_5m_breakout_two_evidence_v1", "breakout requires two fixed independent confirmations", "breakout plus two of flow/impulse/relative", _trend_two_evidence),
)


def run_lab(*, symbols: tuple[str, ...] = SYMBOLS, data_dir: str | Path = "data/historical", micro_dir: str | Path = "data/microstructure", futures_dir: str | Path = "data/futures_context", random_runs: int = DEFAULT_RANDOM_RUNS, monte_carlo_runs: int = DEFAULT_MONTE_CARLO_RUNS, horizon_hours: tuple[int, ...] = HORIZON_HOURS, start: str | None = None, end: str | None = None, lookback_days: int | None = PRIMARY_LOOKBACK_DAYS, heavy_checks: bool = True, variant_ids: tuple[str, ...] | None = None) -> dict[str, Any]:
    hourly_raw = build_cross_asset_frames(symbols, timeframe="1h", data_dir=data_dir, micro_dir=micro_dir, futures_dir=futures_dir)
    hourly, window = resolve_research_window(hourly_raw, start=start, end=end, lookback_days=lookback_days)
    minute_raw = build_cross_asset_frames(symbols, timeframe="5m", data_dir=data_dir, micro_dir=micro_dir, futures_dir=futures_dir)
    reports: list[dict[str, Any]] = []
    for symbol in symbols:
        if symbol not in hourly or symbol not in minute_raw:
            continue
        hour = prepare_frame(hourly[symbol])
        minute = minute_raw[symbol].loc[(minute_raw[symbol].index >= window["start"]) & (minute_raw[symbol].index <= window["end"] + pd.Timedelta(hours=1))].copy()
        frame = merge_closed_hour_context(prepare_frame(minute), hour)
        selected_variants = [item for item in VARIANTS if variant_ids is None or item[0] in variant_ids]
        for variant_id, mechanism, evidence, builder in selected_variants:
            long_signal, short_signal = builder(frame)
            for side, signal in (("LONG", long_signal), ("SHORT", short_signal)):
                for hours in horizon_hours:
                    horizon = hours * 12
                    result = score(frame, signal, side=side, horizon=horizon, random_runs=random_runs, monte_carlo_runs=monte_carlo_runs, heavy_checks=heavy_checks)
                    result.update({"variant": variant_id, "mechanism": mechanism, "evidence": evidence, "symbol": symbol, "timeframe": "5m_trigger_1h_trend_setup", "side": side, "horizon_hours": hours, "horizon_bars": horizon})
                    reports.append(result)
    rankings: list[dict[str, Any]] = []
    selected_variants = [item for item in VARIANTS if variant_ids is None or item[0] in variant_ids]
    for variant_id, mechanism, evidence, _ in selected_variants:
        for side in ("LONG", "SHORT"):
            for hours in horizon_hours:
                rows = [r for r in reports if r["variant"] == variant_id and r["side"] == side and r["horizon_hours"] == hours]
                holdout = sum((r["chronological_splits"]["holdout_20"].get("total_pnl_bps") or 0.0) > 0.0 for r in rows)
                recent = sum((r["recent_120d"].get("total_pnl_bps") or 0.0) > 0.0 for r in rows)
                controls = sum(bool(r["validation_gates"]["metrics"].get("shifted_random_control_lift")) for r in rows)
                pfs = [r["metrics"].get("profit_factor") for r in rows if r["metrics"].get("profit_factor") is not None]
                rankings.append({"variant": variant_id, "side": side, "horizon_hours": hours, "symbol_count": len(rows), "holdout_positive_symbols": holdout, "recent_positive_symbols": recent, "control_pass_symbols": controls, "mean_profit_factor": float(np.mean(pfs)) if pfs else None, "portfolio_research_candidate": bool(len(rows) == len(symbols) and holdout >= 2 and recent >= 2 and controls >= 2)})
    return {"schema_version": "one_hour_setup_5m_continuation_lab_v1", "report": "1h_trend_setup_5m_trigger_timing_research", "research_only": True, "live_promotion": False, "strategy_candidate_generation": False, "symbols": list(symbols), "timeframe": "5m_trigger_1h_trend_setup", "date_window": window, "primary_window_policy": "latest_common_1h_window_default_730_days", "causal_policy": "previous_closed_1h_context_5m_trigger_next_5m_open", "variants": [{"id": v[0], "mechanism": v[1], "evidence": v[2]} for v in selected_variants], "reports": reports, "rankings": rankings, "promotion_status": "NO_PROMOTION_RESEARCH_ONLY"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default="analysis/reports/one_hour_setup_5m_continuation_lab_730d_v1.json")
    parser.add_argument("--random-runs", type=int, default=DEFAULT_RANDOM_RUNS)
    parser.add_argument("--monte-carlo-runs", type=int, default=DEFAULT_MONTE_CARLO_RUNS)
    parser.add_argument("--horizon-hours", nargs="+", type=int, default=list(HORIZON_HOURS))
    parser.add_argument("--fast", action="store_true", help="skip shifted/random/walk-forward checks for a broad timing screen")
    parser.add_argument("--variants", nargs="+", choices=[item[0] for item in VARIANTS])
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--lookback-days", type=int, default=PRIMARY_LOOKBACK_DAYS)
    parser.add_argument("--full-history", action="store_true")
    args = parser.parse_args()
    report = run_lab(random_runs=args.random_runs, monte_carlo_runs=args.monte_carlo_runs, horizon_hours=tuple(args.horizon_hours), start=args.start, end=args.end, lookback_days=None if args.full_history else args.lookback_days, heavy_checks=not args.fast, variant_ids=tuple(args.variants) if args.variants else None)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {path} | reports={len(report['reports'])}")
    for row in sorted(report["rankings"], key=lambda item: (item["portfolio_research_candidate"], item["control_pass_symbols"], item["holdout_positive_symbols"], item["mean_profit_factor"] or -np.inf), reverse=True)[:12]:
        print(f"{row['variant']} {row['side']} h={row['horizon_hours']} | holdout={row['holdout_positive_symbols']}/{row['symbol_count']} recent={row['recent_positive_symbols']}/{row['symbol_count']} controls={row['control_pass_symbols']}/{row['symbol_count']} pf={row['mean_profit_factor']} candidate={row['portfolio_research_candidate']}")


if __name__ == "__main__":
    main()
