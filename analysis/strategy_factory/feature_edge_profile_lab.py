# -*- coding: utf-8 -*-
"""Pre-registered univariate price-action edge profiles on the common 1h window.

This is an exploratory layer between feature construction and a strategy
blueprint.  It asks a narrow question for every feature: when the feature is
in an extreme, is the *next* move different from the random/event-time
baseline after realistic costs?  It does not combine features, optimize
thresholds, or create candidates.  Thresholds are rolling and shifted, so the
current candle is never used to decide its own percentile.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ in {None, ""}:  # pragma: no cover - CLI path bootstrap
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.alpha_features import build_cross_asset_frames
from analysis.strategy_factory.alpha_research_runner import _large_move_recall, _monte_carlo
from analysis.strategy_factory.blueprint import evaluate_validation_gates
from analysis.strategy_factory.event_study_core import (
    EventStudyConfig,
    cost_series,
    event_index,
    non_overlapping_event_index,
    pnl_for_events,
    random_controls,
    shifted_controls,
    summarize_pnl,
)
from analysis.strategy_factory.liquidity_reversal_edge_lab import _path_metrics, _scenario_stress, _walk_forward, _s
from analysis.strategy_factory.research_window import PRIMARY_LOOKBACK_DAYS, resolve_research_window


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (4, 8, 12, 24)
DEFAULT_RANDOM_RUNS = 30
DEFAULT_MONTE_CARLO_RUNS = 50


@dataclass(frozen=True)
class FeatureSpec:
    id: str
    column: str
    role: str
    orientation: str
    quantile: float = 0.80
    window: int = 240


# These are deliberately fixed before looking at the results.  Directional
# features are tested in their natural continuation direction; positioning and
# range-location features are tested contrarian; direct event flags are not
# converted into a continuous threshold.
FEATURES = (
    FeatureSpec("ema50_slope_continuation", "ema_50_slope_12_pct", "trend continuation", "continuation"),
    FeatureSpec("ema200_slope_continuation", "ema_200_slope_12_pct", "trend continuation", "continuation"),
    FeatureSpec("impulse_continuation", "impulse_signed_atr", "directional displacement", "continuation"),
    FeatureSpec("close_location_continuation", "close_location_signed", "directional close location", "continuation"),
    FeatureSpec("relative_strength_continuation", "relative_strength_24", "cross-coin leadership", "continuation"),
    FeatureSpec("delta_continuation", "delta_ratio", "aggressive flow direction", "continuation"),
    FeatureSpec("cvd_continuation", "cvd_slope_12", "cumulative flow direction", "continuation"),
    FeatureSpec("range_position_reversion", "range_position_20", "balance location", "reversion"),
    FeatureSpec("funding_reversion", "funding_rate", "perpetual positioning", "reversion"),
    FeatureSpec("basis_reversion", "basis_pct", "perpetual basis", "reversion"),
    FeatureSpec("sweep_low_reclaim", "sweep_low_reclaim", "liquidity reclaim", "direct_long"),
    FeatureSpec("sweep_high_rejection", "sweep_high_rejection", "liquidity rejection", "direct_short"),
    FeatureSpec("breakout_acceptance_up", "breakout_acceptance_up", "breakout acceptance", "direct_long"),
    FeatureSpec("breakout_acceptance_down", "breakout_acceptance_down", "breakout acceptance", "direct_short"),
    FeatureSpec("failed_breakout_up", "pa_failed_breakout_up", "failed breakout reversal", "direct_short"),
    FeatureSpec("failed_breakout_down", "pa_failed_breakout_down", "failed breakout reversal", "direct_long"),
)


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    return pd.to_numeric(series, errors="coerce").fillna(0.0).ne(0.0)


def build_signal(frame: pd.DataFrame, spec: FeatureSpec, side: str) -> pd.Series:
    """Build one causal event stream without feature/threshold lookahead."""

    if spec.orientation == "direct_long":
        return _as_bool(frame.get(spec.column, pd.Series(False, index=frame.index))) if side == "LONG" else pd.Series(False, index=frame.index)
    if spec.orientation == "direct_short":
        return _as_bool(frame.get(spec.column, pd.Series(False, index=frame.index))) if side == "SHORT" else pd.Series(False, index=frame.index)

    value = pd.to_numeric(frame.get(spec.column, pd.Series(np.nan, index=frame.index)), errors="coerce")
    if spec.orientation == "continuation":
        high_side, low_side = "LONG", "SHORT"
    else:
        high_side, low_side = "SHORT", "LONG"
    min_periods = min(spec.window, max(40, spec.window // 3))
    threshold = value.rolling(spec.window, min_periods=min_periods).quantile(spec.quantile).shift(1)
    lower = value.rolling(spec.window, min_periods=min_periods).quantile(1.0 - spec.quantile).shift(1)
    if side == high_side:
        return value.ge(threshold).fillna(False)
    if side == low_side:
        return value.le(lower).fillna(False)
    return pd.Series(False, index=frame.index)


def _split(frame: pd.DataFrame, events: pd.Index, config: EventStudyConfig) -> dict[str, Any]:
    n = len(frame.index)
    empty = summarize_pnl(np.array([], dtype=float))
    if n == 0:
        return {"train_60": empty, "validation_20": empty, "holdout_20": empty}
    b1, b2 = frame.index[int(n * 0.60)], frame.index[int(n * 0.80)]
    return {
        "train_60": summarize_pnl(pnl_for_events(frame, events[events < b1], config)),
        "validation_20": summarize_pnl(pnl_for_events(frame, events[(events >= b1) & (events < b2)], config)),
        "holdout_20": summarize_pnl(pnl_for_events(frame, events[events >= b2], config)),
    }


def score(frame: pd.DataFrame, signal: pd.Series, *, side: str, horizon: int, random_runs: int, monte_carlo_runs: int) -> dict[str, Any]:
    signal = signal.reindex(frame.index).fillna(False).astype(bool)
    raw = event_index(frame, signal, horizon)
    events = non_overlapping_event_index(frame, signal, horizon)
    executable = pd.Series(False, index=frame.index, dtype=bool)
    executable.loc[events] = True
    config = EventStudyConfig(horizon=horizon, side=side, random_runs=random_runs)
    pnl = pnl_for_events(frame, events, config)
    metrics = summarize_pnl(pnl)
    split = _split(frame, events, config)
    recent = events[events >= frame.index.max() - pd.Timedelta(days=120)]
    recent_stats = summarize_pnl(pnl_for_events(frame, recent, config))
    shifted = shifted_controls(frame, executable, config)
    random = random_controls(frame, executable, config)
    random_p50 = (random.get("total_pnl_bps") or {}).get("p50") if isinstance(random, dict) else None
    shifted_totals = [float(v["total_pnl_bps"]) for v in shifted.values() if v.get("total_pnl_bps") is not None]
    costs = pd.to_numeric(cost_series(frame, config).reindex(events), errors="coerce").dropna()
    stress = _scenario_stress(pnl, costs)
    walk = _walk_forward(frame, executable, config, folds=3)
    mc = _monte_carlo(pnl, runs=monte_carlo_runs)
    gate_metrics = {
        "closed_trades": metrics.get("trades", 0),
        "profit_factor": metrics.get("profit_factor"),
        "recent_120d_pnl_pct": float(recent_stats.get("total_pnl_bps") or -np.inf) / 100.0,
        "holdout_pnl_pct": float(split["holdout_20"].get("total_pnl_bps") or -np.inf) / 100.0,
        "stress_pnl_pct": float(stress.get("net_pnl_bps") or -np.inf) / 100.0,
        "max_drawdown_pct": float(metrics.get("max_drawdown_bps") or np.inf) / 100.0,
        "shifted_random_control_lift": bool(random_p50 is not None and float(metrics.get("total_pnl_bps") or -np.inf) > float(random_p50) and (not shifted_totals or float(metrics.get("total_pnl_bps") or -np.inf) > max(shifted_totals))),
        "backtest_ledger_audit_pass": False,
        "stress_backtest_ledger_audit_pass": False,
        "walk_forward_pass": int(walk.get("positive_fold_count", 0)) >= 2,
        "monte_carlo_pass": float(mc.get("terminal_positive_rate", 0.0)) >= 0.50,
        "scenario_stress_pass": float(stress.get("net_pnl_bps") or -np.inf) > 0.0,
    }
    return {
        "raw_signal_events": int(len(raw)),
        "non_overlapping_events": int(len(events)),
        "metrics": metrics,
        "recent_120d": recent_stats,
        "chronological_splits": split,
        "mfe_mae": _path_metrics(frame, events, side, horizon),
        "fee_slippage": {"dynamic_cost_median_bps": float(costs.median()) if len(costs) else None, "dynamic_cost_p90_bps": float(costs.quantile(0.90)) if len(costs) else None},
        "walk_forward": walk,
        "monte_carlo": mc,
        "scenario_stress": stress,
        "large_move_recall": _large_move_recall(frame, executable, horizon),
        "shifted_controls": shifted,
        "random_controls": random,
        "validation_gates": {"metrics": gate_metrics, "decision": evaluate_validation_gates(gate_metrics, gate_set="standard_1h_v1")},
    }


def run_lab(*, symbols: tuple[str, ...] = SYMBOLS, data_dir: str | Path = "data/historical", micro_dir: str | Path = "data/microstructure", futures_dir: str | Path = "data/futures_context", random_runs: int = DEFAULT_RANDOM_RUNS, monte_carlo_runs: int = DEFAULT_MONTE_CARLO_RUNS, horizons: tuple[int, ...] = HORIZONS, start: str | None = None, end: str | None = None, lookback_days: int | None = PRIMARY_LOOKBACK_DAYS) -> dict[str, Any]:
    raw = build_cross_asset_frames(symbols, timeframe="1h", data_dir=data_dir, micro_dir=micro_dir, futures_dir=futures_dir)
    frames, window = resolve_research_window(raw, start=start, end=end, lookback_days=lookback_days)
    reports: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        for spec in FEATURES:
            if spec.column not in frame.columns:
                continue
            for side in ("LONG", "SHORT"):
                signal = build_signal(frame, spec, side)
                for horizon_hours in horizons:
                    result = score(frame, signal, side=side, horizon=int(horizon_hours), random_runs=random_runs, monte_carlo_runs=monte_carlo_runs)
                    result.update({"feature": spec.id, "column": spec.column, "role": spec.role, "orientation": spec.orientation, "symbol": symbol, "timeframe": "1h", "side": side, "horizon_hours": horizon_hours, "quantile": spec.quantile, "threshold_window": spec.window})
                    reports.append(result)
    rankings: list[dict[str, Any]] = []
    for spec in FEATURES:
        for side in ("LONG", "SHORT"):
            for horizon_hours in horizons:
                rows = [r for r in reports if r["feature"] == spec.id and r["side"] == side and r["horizon_hours"] == horizon_hours]
                holdout = sum((r["chronological_splits"]["holdout_20"].get("total_pnl_bps") or 0.0) > 0 for r in rows)
                recent = sum((r["recent_120d"].get("total_pnl_bps") or 0.0) > 0 for r in rows)
                controls = sum(bool(r["validation_gates"]["metrics"].get("shifted_random_control_lift")) for r in rows)
                trades = sum(int(r["metrics"].get("trades") or 0) for r in rows)
                total = sum(float(r["metrics"].get("total_pnl_bps") or 0.0) for r in rows)
                pfs = [r["metrics"].get("profit_factor") for r in rows if r["metrics"].get("profit_factor") is not None]
                rankings.append({"feature": spec.id, "role": spec.role, "side": side, "horizon_hours": horizon_hours, "symbol_count": len(rows), "total_trades": trades, "pooled_total_pnl_bps": total, "holdout_positive_symbols": holdout, "recent_positive_symbols": recent, "control_pass_symbols": controls, "mean_profit_factor": float(np.mean(pfs)) if pfs else None, "research_lead": bool(len(rows) == len(symbols) and trades >= 80 and holdout >= 2 and recent >= 2 and controls >= 2)})
    return {"schema_version": "feature_edge_profile_lab_1h_v1", "report": "pre_registered_univariate_price_action_edge_profiles", "research_only": True, "live_promotion": False, "strategy_candidate_generation": False, "symbols": list(symbols), "timeframe": "1h", "date_window": window, "primary_window_policy": "latest_common_1h_window_default_730_days", "causal_policy": "current_closed_1h_feature_next_1h_open", "feature_specs": [{"id": s.id, "column": s.column, "role": s.role, "orientation": s.orientation, "quantile": s.quantile, "threshold_window": s.window} for s in FEATURES], "reports": reports, "rankings": rankings, "promotion_status": "NO_PROMOTION_RESEARCH_ONLY"}


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default="analysis/reports/feature_edge_profile_lab_1h_730d_v1.json")
    parser.add_argument("--random-runs", type=int, default=DEFAULT_RANDOM_RUNS)
    parser.add_argument("--monte-carlo-runs", type=int, default=DEFAULT_MONTE_CARLO_RUNS)
    parser.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS))
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--lookback-days", type=int, default=PRIMARY_LOOKBACK_DAYS)
    parser.add_argument("--full-history", action="store_true")
    args = parser.parse_args()
    report = run_lab(random_runs=args.random_runs, monte_carlo_runs=args.monte_carlo_runs, horizons=tuple(args.horizons), start=args.start, end=args.end, lookback_days=None if args.full_history else args.lookback_days)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {path} | reports={len(report['reports'])}")
    for row in sorted(report["rankings"], key=lambda item: (item["research_lead"], item["control_pass_symbols"], item["holdout_positive_symbols"], item["pooled_total_pnl_bps"]), reverse=True)[:20]:
        print(f"{row['feature']} {row['side']} h={row['horizon_hours']} | trades={row['total_trades']} holdout={row['holdout_positive_symbols']}/{row['symbol_count']} recent={row['recent_positive_symbols']}/{row['symbol_count']} controls={row['control_pass_symbols']}/{row['symbol_count']} pooled={row['pooled_total_pnl_bps']:.1f} lead={row['research_lead']}")


if __name__ == "__main__":
    main()
