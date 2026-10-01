# -*- coding: utf-8 -*-
"""Pre-registered 1h volatility-expansion and directional continuation lab."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

if __package__ in {None, ""}:  # pragma: no cover - CLI path bootstrap
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.alpha_features import build_cross_asset_frames
from analysis.strategy_factory.liquidity_reversal_edge_lab import (
    _json_safe,
    _s,
    prepare_frame,
    score_variant,
)
from analysis.strategy_factory.research_window import PRIMARY_LOOKBACK_DAYS, resolve_research_window


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (4, 8, 12, 16, 24)
DEFAULT_RANDOM_RUNS = 50
DEFAULT_MONTE_CARLO_RUNS = 100


def _breakout(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    close = _s(frame, "close")
    high = _s(frame, "high")
    low = _s(frame, "low")
    loc = _s(frame, "close_location_pct")
    body = _s(frame, "body_to_range")
    rvol = _s(frame, "rvol_20")
    expansion = _s(frame, "range_expansion_ratio")
    slope = _s(frame, "ema_50_slope_12_pct")
    long = (
        frame["high_vol_trend_state"]
        & close.gt(frame["prior_high_20"])
        & loc.ge(0.60)
        & body.ge(0.50)
        & rvol.ge(1.10)
        & expansion.ge(1.05)
        & slope.ge(0.0)
        & frame["pa_breakout_distance_atr"].between(0.0, 1.50)
    )
    short = (
        frame["high_vol_trend_state"]
        & close.lt(frame["prior_low_20"])
        & loc.le(0.40)
        & body.ge(0.50)
        & rvol.ge(1.10)
        & expansion.ge(1.05)
        & slope.le(0.0)
        & frame["pa_breakout_distance_atr"].between(0.0, 1.50)
    )
    return long, short


def _breakout_flow(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    long, short = _breakout(frame)
    delta = _s(frame, "total_delta_ratio")
    return long & delta.ge(0.0), short & delta.le(0.0)


def _breakout_large_flow(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    long, short = _breakout(frame)
    return (
        long & frame["large_flow_ready"] & frame["agg_large_buy_quote_50k"].gt(frame["large_buy_p90_240"]),
        short & frame["large_flow_ready"] & frame["agg_large_sell_quote_50k"].gt(frame["large_sell_p90_240"]),
    )


def _pullback_reclaim(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    return (
        frame["high_vol_trend_state"] & _s(frame, "pa_pullback_reclaim_up", 0.0).astype(bool) & _s(frame, "pa_up_score").ge(6),
        frame["high_vol_trend_state"] & _s(frame, "pa_pullback_reclaim_down", 0.0).astype(bool) & _s(frame, "pa_down_score").ge(6),
    )


def _shock_sweep_reclaim(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    return (
        frame["high_vol_shock_state"] & frame["sweep_low_reclaim"] & _s(frame, "close_location_pct").ge(0.60) & _s(frame, "total_delta_ratio").ge(-0.10),
        frame["high_vol_shock_state"] & frame["sweep_high_rejection"] & _s(frame, "close_location_pct").le(0.40) & _s(frame, "total_delta_ratio").le(0.10),
    )


VARIANTS: tuple[tuple[str, str, str, Callable[[pd.DataFrame], tuple[pd.Series, pd.Series]]], ...] = (
    ("volatility_expansion_breakout_v1", "high-volatility directional expansion accepted beyond prior structure", "state, displacement, participation, close location", _breakout),
    ("volatility_expansion_breakout_flow_v1", "directional expansion accepted with aligned taker flow", "breakout plus total-flow sign", _breakout_flow),
    ("volatility_expansion_breakout_large_flow_v1", "large aggressive flow is accepted rather than rejected", "breakout plus 50k large-flow p90", _breakout_large_flow),
    ("volatility_expansion_pullback_reclaim_v1", "high-volatility impulse resumes after a causal pullback reclaim", "price-action pullback/reclaim plus trend state", _pullback_reclaim),
    ("volatility_expansion_shock_sweep_reclaim_v1", "low-efficiency volatility shock resolves after a liquidity failure", "shock state plus symmetric sweep/reclaim", _shock_sweep_reclaim),
)


def run_lab(*, symbols: tuple[str, ...] = SYMBOLS, data_dir: str | Path = "data/historical", micro_dir: str | Path = "data/microstructure", futures_dir: str | Path = "data/futures_context", random_runs: int = DEFAULT_RANDOM_RUNS, monte_carlo_runs: int = DEFAULT_MONTE_CARLO_RUNS, horizons: tuple[int, ...] = HORIZONS, start: str | None = None, end: str | None = None, lookback_days: int | None = PRIMARY_LOOKBACK_DAYS) -> dict[str, Any]:
    raw = build_cross_asset_frames(symbols, timeframe="1h", data_dir=data_dir, micro_dir=micro_dir, futures_dir=futures_dir)
    frames, window = resolve_research_window(raw, start=start, end=end, lookback_days=lookback_days)
    reports: list[dict[str, Any]] = []
    for symbol, source in frames.items():
        frame = prepare_frame(source)
        for variant_id, mechanism, evidence, builder in VARIANTS:
            long_signal, short_signal = builder(frame)
            for side, signal in (("LONG", long_signal), ("SHORT", short_signal)):
                for horizon in horizons:
                    result = score_variant(frame, signal, side=side, horizon=horizon, random_runs=random_runs, monte_carlo_runs=monte_carlo_runs)
                    result.update({"variant": variant_id, "mechanism": mechanism, "evidence": evidence, "symbol": symbol, "timeframe": "1h", "side": side, "horizon_bars": horizon})
                    reports.append(result)
    rankings: list[dict[str, Any]] = []
    for variant_id, mechanism, evidence, _ in VARIANTS:
        for side in ("LONG", "SHORT"):
            for horizon in horizons:
                rows = [r for r in reports if r["variant"] == variant_id and r["side"] == side and r["horizon_bars"] == horizon]
                holdout = sum((r["chronological_splits"]["holdout_20"].get("total_pnl_bps") or 0.0) > 0.0 for r in rows)
                recent = sum((r["recent_120d"].get("total_pnl_bps") or 0.0) > 0.0 for r in rows)
                controls = sum(bool(r["validation_gates"]["metrics"].get("shifted_random_control_lift")) for r in rows)
                pfs = [r["metrics"].get("profit_factor") for r in rows if r["metrics"].get("profit_factor") is not None]
                rankings.append({"variant": variant_id, "side": side, "horizon_bars": horizon, "symbol_count": len(rows), "holdout_positive_symbols": holdout, "recent_positive_symbols": recent, "control_pass_symbols": controls, "mean_profit_factor": float(np.mean(pfs)) if pfs else None, "portfolio_research_candidate": bool(len(rows) == len(symbols) and holdout >= 2 and recent >= 2 and controls >= 2)})
    return {"schema_version": "volatility_expansion_edge_lab_v1", "report": "enhanced_trader_volatility_expansion_research", "research_only": True, "live_promotion": False, "strategy_candidate_generation": False, "symbols": list(symbols), "timeframe": "1h", "date_window": window, "primary_window_policy": "latest_common_window_default_730_days", "causal_policy": "closed_candle_signal_next_open_rolling_context_shifted_one_bar", "variants": [{"id": v[0], "mechanism": v[1], "evidence": v[2]} for v in VARIANTS], "reports": reports, "rankings": rankings, "promotion_status": "NO_PROMOTION_RESEARCH_ONLY"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default="analysis/reports/volatility_expansion_edge_lab_1h_730d_v1.json")
    parser.add_argument("--random-runs", type=int, default=DEFAULT_RANDOM_RUNS)
    parser.add_argument("--monte-carlo-runs", type=int, default=DEFAULT_MONTE_CARLO_RUNS)
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--lookback-days", type=int, default=PRIMARY_LOOKBACK_DAYS)
    parser.add_argument("--full-history", action="store_true")
    args = parser.parse_args()
    report = run_lab(random_runs=args.random_runs, monte_carlo_runs=args.monte_carlo_runs, start=args.start, end=args.end, lookback_days=None if args.full_history else args.lookback_days)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {path} | reports={len(report['reports'])}")
    for row in sorted(report["rankings"], key=lambda item: (item["portfolio_research_candidate"], item["control_pass_symbols"], item["holdout_positive_symbols"], item["mean_profit_factor"] or -np.inf), reverse=True)[:12]:
        print(f"{row['variant']} {row['side']} h={row['horizon_bars']} | holdout={row['holdout_positive_symbols']}/{row['symbol_count']} recent={row['recent_positive_symbols']}/{row['symbol_count']} controls={row['control_pass_symbols']}/{row['symbol_count']} pf={row['mean_profit_factor']} candidate={row['portfolio_research_candidate']}")


if __name__ == "__main__":
    main()
