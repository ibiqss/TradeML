# -*- coding: utf-8 -*-
"""Pre-registered, blueprint-first mechanism research for Enhanced Trader.

This is a diagnostic research lab, not a parameter optimizer. The variants are
explicitly specified, evaluated causally and reported per coin/direction before
any pooled result is considered.
"""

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
from analysis.strategy_factory.alpha_research_runner import (
    _large_move_recall,
    _monte_carlo,
    _path_metrics,
    _scenario_stress,
    _walk_forward,
)
from analysis.strategy_factory.blueprint import evaluate_validation_gates, load_blueprint, validate_blueprint
from analysis.strategy_factory.event_study_core import (
    EventStudyConfig,
    cost_summary,
    cost_series,
    event_index,
    non_overlapping_event_index,
    pnl_for_events,
    random_controls,
    recent_stats,
    shifted_controls,
    summarize_pnl,
    year_stats,
)
from analysis.strategy_factory.research_window import PRIMARY_LOOKBACK_DAYS, resolve_research_window


def _s(frame: pd.DataFrame, column: str, default: float = np.nan) -> pd.Series:
    if column in frame.columns:
        return pd.to_numeric(frame[column], errors="coerce")
    return pd.Series(default, index=frame.index, dtype=float)


def _score_report(
    frame: pd.DataFrame,
    signal: pd.Series,
    *,
    side: str,
    timeframe: str,
    horizon: int,
    random_runs: int,
    monte_carlo_runs: int,
) -> dict[str, Any]:
    config = EventStudyConfig(horizon=horizon, side=side, random_runs=random_runs)
    # The raw event stream is useful for diagnosis, but validation must count
    # executable fixed-horizon trades rather than overlapping hypothetical
    # entries.  First-signal-wins matches the research replay contract.
    raw_events = event_index(frame, signal, horizon)
    events = non_overlapping_event_index(frame, signal, horizon)
    executable_signal = pd.Series(False, index=frame.index, dtype=bool)
    executable_signal.loc[events] = True
    pnl = pnl_for_events(frame, events, config)
    metrics = summarize_pnl(pnl)
    recent = recent_stats(frame, events, config)
    split = frame.index[int(len(frame.index) * 0.70)] if len(frame.index) else None
    holdout_events = events[events >= split] if split is not None else events[:0]
    holdout = summarize_pnl(pnl_for_events(frame, holdout_events, config))
    costs = pd.to_numeric(cost_series(frame, config).reindex(events), errors="coerce").dropna()
    mfe_mae = _path_metrics(frame, events, side, horizon)
    walk_forward = _walk_forward(frame, executable_signal, config, folds=3)
    monte_carlo = _monte_carlo(pnl, runs=monte_carlo_runs)
    scenario_stress = _scenario_stress(pnl, costs)
    large_move_recall = _large_move_recall(frame, executable_signal, horizon)
    # Controls must use the same non-overlapping trade stream; comparing a
    # filtered executable stream with the raw overlapping signal would make
    # the control gate mathematically inconsistent.
    shifted = shifted_controls(frame, executable_signal, config)
    random = random_controls(frame, executable_signal, config)
    random_p50 = (random.get("total_pnl_bps") or {}).get("p50") if isinstance(random, dict) else None
    shifted_totals = [
        float(item["total_pnl_bps"])
        for item in shifted.values()
        if isinstance(item, dict) and item.get("total_pnl_bps") is not None
    ]
    stress = cost_summary(frame, events, config)
    gate_metrics = {
        "closed_trades": metrics.get("trades", 0),
        "profit_factor": metrics.get("profit_factor"),
        "recent_120d_pnl_pct": float(recent.get("120d", {}).get("total_pnl_bps") or -np.inf) / 100.0,
        "holdout_pnl_pct": float(holdout.get("total_pnl_bps") or -np.inf) / 100.0,
        "stress_pnl_pct": float(scenario_stress.get("net_pnl_bps") or -np.inf) / 100.0,
        "max_drawdown_pct": float(metrics.get("max_drawdown_bps") or np.inf) / 100.0,
        "shifted_random_control_lift": bool(
            random_p50 is not None
            and float(metrics.get("total_pnl_bps") or -np.inf) > float(random_p50)
            and (not shifted_totals or float(metrics.get("total_pnl_bps") or -np.inf) > max(shifted_totals))
        ),
        "backtest_ledger_audit_pass": False,
        "stress_backtest_ledger_audit_pass": False,
        "walk_forward_pass": int(walk_forward.get("positive_fold_count", 0)) >= 2,
        "monte_carlo_pass": float(monte_carlo.get("terminal_positive_rate", 0.0)) >= 0.50,
        "scenario_stress_pass": float(scenario_stress.get("net_pnl_bps") or -np.inf) > 0.0,
    }
    return {
        "metrics": metrics,
        "raw_signal_events": int(len(raw_events)),
        "non_overlapping_events": int(len(events)),
        "recent_120d": recent.get("120d", {}),
        "holdout_last_30pct": holdout,
        "mfe_mae": mfe_mae,
        "year_stats": year_stats(frame, events, config),
        "walk_forward": walk_forward,
        "monte_carlo": monte_carlo,
        "scenario_stress": scenario_stress,
        "large_move_recall": large_move_recall,
        "fee_slippage": stress,
        "shifted_controls": shifted,
        "random_controls": random,
        "validation_gates": {
            "metrics": gate_metrics,
            "decision": evaluate_validation_gates(
                gate_metrics,
                gate_set="standard_1h_v1" if timeframe == "1h" else "standard_5m_v1",
            ),
        },
    }


def _continuation(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    close, high, low = _s(frame, "close"), _s(frame, "high"), _s(frame, "low")
    prior_high, prior_low = _s(frame, "prior_high_20"), _s(frame, "prior_low_20")
    loc, body = _s(frame, "close_location_pct"), _s(frame, "body_to_range")
    rvol, slope = _s(frame, "rvol_20"), _s(frame, "ema_50_slope_12_pct")
    distance_up = _s(frame, "pa_breakout_distance_atr")
    distance_down = distance_up
    long_signal = (close > prior_high) & loc.ge(0.60) & body.ge(0.50) & rvol.ge(1.10) & slope.ge(0.0) & distance_up.between(0.0, 1.50)
    short_signal = (close < prior_low) & loc.le(0.40) & body.ge(0.50) & rvol.ge(1.10) & slope.le(0.0) & distance_down.between(0.0, 1.50)
    return long_signal, short_signal


def _compression(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    close = _s(frame, "close")
    prior_high, prior_low = _s(frame, "prior_high_20"), _s(frame, "prior_low_20")
    compression = _s(frame, "atr_pct_rank_200").shift(1).le(0.35)
    displacement = _s(frame, "range_expansion_ratio").ge(1.35)
    participation = _s(frame, "rvol_20").ge(1.15)
    loc = _s(frame, "close_location_pct")
    return (
        compression & displacement & participation & (close > prior_high) & loc.ge(0.60),
        compression & displacement & participation & (close < prior_low) & loc.le(0.40),
    )


def _sweep(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    close, high, low = _s(frame, "close"), _s(frame, "high"), _s(frame, "low")
    prior_high, prior_low = _s(frame, "prior_high_20"), _s(frame, "prior_low_20")
    position = _s(frame, "range_position_20")
    loc = _s(frame, "close_location_pct")
    lower_wick, upper_wick = _s(frame, "lower_wick_to_range"), _s(frame, "upper_wick_to_range")
    flow = _s(frame, "delta_ratio", _s(frame, "agg_delta_ratio", 0.0))
    return (
        (low < prior_low) & (close > prior_low) & position.le(0.30) & loc.ge(0.60) & lower_wick.ge(0.35) & flow.ge(-0.10),
        (high > prior_high) & (close < prior_high) & position.ge(0.70) & loc.le(0.40) & upper_wick.ge(0.35) & flow.le(0.10),
    )


def _leadership(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    close, high, low = _s(frame, "close"), _s(frame, "high"), _s(frame, "low")
    prior_high_5 = high.shift(1).rolling(5, min_periods=5).max()
    prior_low_5 = low.shift(1).rolling(5, min_periods=5).min()
    relative_z = _s(frame, "relative_strength_z_96")
    rank, peers = _s(frame, "cross_sectional_rank_24"), _s(frame, "peer_count", 0.0)
    loc = _s(frame, "close_location_pct")
    return (
        peers.ge(2) & relative_z.ge(1.0) & rank.ge(0.67) & (close > prior_high_5) & loc.ge(0.55),
        peers.ge(2) & relative_z.le(-1.0) & rank.le(0.33) & (close < prior_low_5) & loc.le(0.45),
    )


def _pullback_anticipation(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Test earlier trend participation before a structure break is accepted."""

    close, ema50 = _s(frame, "close"), _s(frame, "ema_50")
    prior_high, prior_low = _s(frame, "prior_high_20"), _s(frame, "prior_low_20")
    atr = _s(frame, "atr_14").replace(0.0, np.nan)
    distance_to_high = (prior_high - close) / atr
    distance_to_low = (close - prior_low) / atr
    position = _s(frame, "range_position_20")
    loc, rvol, slope = _s(frame, "close_location_pct"), _s(frame, "rvol_20"), _s(frame, "ema_50_slope_12_pct")
    long_signal = (
        close.le(prior_high)
        & distance_to_high.between(0.0, 1.5)
        & close.gt(ema50)
        & slope.ge(0.0)
        & position.between(0.50, 0.95)
        & loc.ge(0.45)
        & rvol.ge(0.80)
    )
    short_signal = (
        close.ge(prior_low)
        & distance_to_low.between(0.0, 1.5)
        & close.lt(ema50)
        & slope.le(0.0)
        & position.between(0.05, 0.50)
        & loc.le(0.55)
        & rvol.ge(0.80)
    )
    return long_signal, short_signal


def _balance_rotation(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    position = _s(frame, "range_position_20")
    volatility_rank = _s(frame, "atr_pct_rank_200")
    loc = _s(frame, "close_location_pct")
    prior_high, prior_low = _s(frame, "prior_high_20"), _s(frame, "prior_low_20")
    close = _s(frame, "close")
    lower_wick, upper_wick = _s(frame, "lower_wick_to_range"), _s(frame, "upper_wick_to_range")
    rvol = _s(frame, "rvol_20")
    long_signal = (
        volatility_rank.le(0.75)
        & position.le(0.25)
        & close.gt(prior_low)
        & loc.ge(0.45)
        & lower_wick.ge(0.15)
        & rvol.le(1.75)
    )
    short_signal = (
        volatility_rank.le(0.75)
        & position.ge(0.75)
        & close.lt(prior_high)
        & loc.le(0.55)
        & upper_wick.ge(0.15)
        & rvol.le(1.75)
    )
    return long_signal, short_signal


def _relative_strength_reversion(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    close, prior_high, prior_low = _s(frame, "close"), _s(frame, "prior_high_20"), _s(frame, "prior_low_20")
    relative_z = _s(frame, "relative_strength_z_96")
    rank, peers = _s(frame, "cross_sectional_rank_24"), _s(frame, "peer_count", 0.0)
    position, loc = _s(frame, "range_position_20"), _s(frame, "close_location_pct")
    return (
        peers.ge(2) & relative_z.le(-1.0) & rank.le(0.33) & position.between(0.20, 0.65) & close.gt(prior_low) & loc.ge(0.45),
        peers.ge(2) & relative_z.ge(1.0) & rank.ge(0.67) & position.between(0.35, 0.80) & close.lt(prior_high) & loc.le(0.55),
    )


VARIANTS: tuple[dict[str, Any], ...] = (
    {"id": "enhanced_trader_continuation_acceptance_v2", "family": "trend_continuation", "builder": _continuation, "horizon_1h": 16, "horizon_5m": 96},
    {"id": "enhanced_trader_compression_expansion_v2", "family": "volatility_expansion", "builder": _compression, "horizon_1h": 16, "horizon_5m": 96},
    {"id": "enhanced_trader_sweep_reclaim_v2", "family": "liquidity_reversal", "builder": _sweep, "horizon_1h": 16, "horizon_5m": 96},
    {"id": "enhanced_trader_leadership_continuation_v2", "family": "relative_strength", "builder": _leadership, "horizon_1h": 16, "horizon_5m": 96},
    {"id": "enhanced_trader_pullback_anticipation_v1", "family": "trend_continuation", "builder": _pullback_anticipation, "horizon_1h": 16, "horizon_5m": 96},
    {"id": "enhanced_trader_balance_rotation_v2", "family": "balance_rotation", "builder": _balance_rotation, "horizon_1h": 16, "horizon_5m": 96},
    {"id": "enhanced_trader_relative_strength_reversion_v1", "family": "relative_strength", "builder": _relative_strength_reversion, "horizon_1h": 16, "horizon_5m": 96},
)


def run_lab(
    *,
    symbols: tuple[str, ...] = ("BTC", "ETH", "SOL"),
    sides: tuple[str, ...] = ("LONG", "SHORT"),
    timeframes: tuple[str, ...] = ("1h",),
    data_dir: str | Path = "data/historical",
    micro_dir: str | Path = "data/microstructure",
    futures_dir: str | Path = "data/futures_context",
    random_runs: int = 25,
    start: str | None = None,
    end: str | None = None,
    lookback_days: int | None = PRIMARY_LOOKBACK_DAYS,
) -> dict[str, Any]:
    normalized_sides = tuple(str(side).upper() for side in sides)
    invalid_sides = set(normalized_sides) - {"LONG", "SHORT"}
    if invalid_sides:
        raise ValueError(f"unsupported side(s): {sorted(invalid_sides)}")
    if not normalized_sides:
        raise ValueError("at least one side is required")
    blueprint_dir = Path("analysis/strategy_factory/blueprints")
    blueprint_checks = {}
    for variant in VARIANTS:
        blueprint = load_blueprint(blueprint_dir / f"{variant['id']}.json")
        blueprint_checks[variant["id"]] = validate_blueprint(blueprint).to_dict()

    reports: list[dict[str, Any]] = []
    date_windows: dict[str, dict[str, Any]] = {}
    for timeframe in timeframes:
        raw_frames = build_cross_asset_frames(
            symbols,
            timeframe=timeframe,
            data_dir=data_dir,
            micro_dir=micro_dir,
            futures_dir=futures_dir,
        )
        frames, date_window = resolve_research_window(
            raw_frames,
            start=start,
            end=end,
            lookback_days=lookback_days,
        )
        date_windows[timeframe] = date_window
        for variant in VARIANTS:
            for symbol, frame in frames.items():
                long_signal, short_signal = variant["builder"](frame)
                for side, signal in (("LONG", long_signal), ("SHORT", short_signal)):
                    if side not in normalized_sides:
                        continue
                    result = _score_report(
                        frame,
                        signal,
                        side=side,
                        timeframe=timeframe,
                        horizon=variant["horizon_1h"] if timeframe == "1h" else variant["horizon_5m"],
                        random_runs=random_runs,
                        monte_carlo_runs=200,
                    )
                    reports.append({
                        "variant": variant["id"],
                        "family": variant["family"],
                        "symbol": symbol,
                        "timeframe": timeframe,
                        "side": side,
                        **result,
                    })

    rankings: list[dict[str, Any]] = []
    for variant in VARIANTS:
        for timeframe in timeframes:
            for side in normalized_sides:
                part = [row for row in reports if row["variant"] == variant["id"] and row["timeframe"] == timeframe and row["side"] == side]
                holdout_positive = sum((row["holdout_last_30pct"].get("total_pnl_bps") or 0.0) > 0.0 for row in part)
                recent_positive = sum((row["recent_120d"].get("total_pnl_bps") or 0.0) > 0.0 for row in part)
                pf_values = [row["metrics"].get("profit_factor") for row in part if row["metrics"].get("profit_factor") is not None]
                rankings.append({
                    "variant": variant["id"],
                    "timeframe": timeframe,
                    "side": side,
                    "symbol_count": len(part),
                    "holdout_positive_symbols": holdout_positive,
                    "recent_positive_symbols": recent_positive,
                    "mean_profit_factor": float(np.mean(pf_values)) if pf_values else None,
                    "portfolio_eligible": holdout_positive >= 2 and recent_positive >= 2 and len(part) == len(symbols),
                })

    return {
        "schema_version": "enhanced_trader_alpha_mechanism_lab_v1",
        "report": "pre_registered_alpha_mechanism_research",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "symbols": list(symbols),
        "sides": list(normalized_sides),
        "timeframes": list(timeframes),
        "date_windows": date_windows,
        "primary_window_policy": "latest_common_window_default_730_days",
        "search_policy": "fixed_pre_registered_variants_no_ga_no_combo_optimizer",
        "blueprint_checks": blueprint_checks,
        "reports": reports,
        "rankings": rankings,
        "promotion_status": "NO_PROMOTION_RESEARCH_ONLY",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=["BTC", "ETH", "SOL"])
    parser.add_argument("--sides", nargs="+", choices=["LONG", "SHORT"], default=["LONG", "SHORT"])
    parser.add_argument("--timeframes", nargs="+", default=["1h"])
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--micro-dir", default="data/microstructure")
    parser.add_argument("--futures-dir", default="data/futures_context")
    parser.add_argument("--random-runs", type=int, default=25)
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--lookback-days", type=int, default=PRIMARY_LOOKBACK_DAYS)
    parser.add_argument("--full-history", action="store_true", help="explicit diagnostic mode; never use for primary selection")
    parser.add_argument("--save", default="analysis/reports/enhanced_trader_alpha_mechanism_lab_v2.json")
    args = parser.parse_args()
    report = run_lab(
        symbols=tuple(str(item).upper() for item in args.symbols),
        sides=tuple(str(item).upper() for item in args.sides),
        timeframes=tuple(args.timeframes),
        data_dir=args.data_dir,
        micro_dir=args.micro_dir,
        futures_dir=args.futures_dir,
        random_runs=args.random_runs,
        start=args.start,
        end=args.end,
        lookback_days=None if args.full_history else args.lookback_days,
    )
    target = Path(args.save)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"saved": str(target), "reports": len(report["reports"]), "rankings": len(report["rankings"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
