# -*- coding: utf-8 -*-
"""Research 1h structure setups with causal 5m trigger timing.

The 1h candle defines the structural reference using the last *closed* 1h
candle.  The next hour is then scanned with 5m candles, allowing an entry when
the level is swept and reclaimed instead of waiting for the next 1h close.
This is the executable interpretation of the timing repair; shifting an 1h
signal into the past remains a non-causal control and is never used here.

Research-only: no candidate, approved, active, shadow, or live artifact is
created by this module.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

if __package__ in {None, ""}:  # pragma: no cover - CLI path bootstrap
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.alpha_features import build_cross_asset_frames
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
from analysis.strategy_factory.liquidity_reversal_edge_lab import (
    _large_flow_absorption,
    _path_metrics,
    _safe_div,
    _s,
    _scenario_stress,
    _walk_forward,
    prepare_frame,
)
from analysis.strategy_factory.alpha_research_runner import _large_move_recall, _monte_carlo
from analysis.strategy_factory.blueprint import evaluate_validation_gates
from analysis.strategy_factory.research_window import PRIMARY_LOOKBACK_DAYS, resolve_research_window


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZON_HOURS = (4, 8, 12, 16, 24)
DEFAULT_RANDOM_RUNS = 50
DEFAULT_MONTE_CARLO_RUNS = 100


def _first_signal_per_hour(signal: pd.Series) -> pd.Series:
    """Keep only the first trigger in each hour; deterministic and causal."""

    signal = signal.fillna(False).astype(bool)
    hour = signal.index.floor("h")
    return signal & signal.groupby(hour).cumsum().eq(1)


def merge_closed_hour_context(
    minute_frame: pd.DataFrame,
    hour_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Attach the previous closed 1h context to each 5m candle.

    An hourly row at ``10:00`` is treated as the candle opening at 10:00 and
    is not available until 11:00.  Moving the context index by one hour makes
    the 09:00 row available from 10:00 onward, which is what a live closed-
    candle implementation can know.
    """

    keep = [
        "prior_low_20",
        "prior_high_20",
        "atr_14",
        "close",
        "relative_strength_24",
        "peer_basket_return_24",
        "ema_50",
        "ema_50_slope_12_pct",
    ]
    available = [column for column in keep if column in hour_frame.columns]
    context = hour_frame[available].copy()
    context.index = context.index + pd.Timedelta(hours=1)
    context = context.rename(columns={column: f"ctx_{column}" for column in available})
    left = minute_frame.reset_index(names="timestamp").sort_values("timestamp")
    right = context.reset_index(names="timestamp").sort_values("timestamp")
    # Parquet files can preserve different datetime resolutions (for example
    # milliseconds on 5m data and microseconds on derived 1h frames).  The
    # as-of join is causal, but pandas still requires identical key dtypes.
    left["timestamp"] = pd.to_datetime(left["timestamp"], errors="coerce").astype("datetime64[ns]")
    right["timestamp"] = pd.to_datetime(right["timestamp"], errors="coerce").astype("datetime64[ns]")
    merged = pd.merge_asof(left, right, on="timestamp", direction="backward")
    return merged.set_index("timestamp").sort_index()


def _hourly_context_ready(frame: pd.DataFrame) -> pd.Series:
    return frame[["ctx_prior_low_20", "ctx_prior_high_20", "ctx_atr_14"]].notna().all(axis=1)


def _base_intrahour(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    ready = _hourly_context_ready(frame)
    low = _s(frame, "low")
    high = _s(frame, "high")
    close = _s(frame, "close")
    loc = _s(frame, "close_location_pct")
    low_depth = _safe_div(frame["ctx_prior_low_20"] - low, frame["ctx_atr_14"].replace(0.0, np.nan))
    high_depth = _safe_div(high - frame["ctx_prior_high_20"], frame["ctx_atr_14"].replace(0.0, np.nan))
    long = ready & low.lt(frame["ctx_prior_low_20"]) & close.gt(frame["ctx_prior_low_20"]) & loc.ge(0.55) & low_depth.between(0.01, 1.50)
    short = ready & high.gt(frame["ctx_prior_high_20"]) & close.lt(frame["ctx_prior_high_20"]) & loc.le(0.45) & high_depth.between(0.01, 1.50)
    return _first_signal_per_hour(long), _first_signal_per_hour(short)


def _flow_confirm(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    base_long, base_short = _base_intrahour(frame)
    delta = _s(frame, "delta_ratio", _s(frame, "agg_delta_ratio"))
    return base_long & delta.ge(0.0), base_short & delta.le(0.0)


def _bar_absorption(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    base_long, base_short = _base_intrahour(frame)
    sell = _s(frame, "sell_absorption_score")
    buy = _s(frame, "buy_absorption_score")
    sell_gate = sell.gt(sell.rolling(240, min_periods=120).quantile(0.75).shift(1))
    buy_gate = buy.gt(buy.rolling(240, min_periods=120).quantile(0.75).shift(1))
    return base_long & sell_gate, base_short & buy_gate


def _large_flow(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    base_long, base_short = _base_intrahour(frame)
    large_long, large_short = _large_flow_absorption(frame)
    return base_long & large_long, base_short & large_short


def _relative_context(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    base_long, base_short = _base_intrahour(frame)
    relative = _s(frame, "ctx_relative_strength_24")
    basket = _s(frame, "ctx_peer_basket_return_24")
    relative_recovery = relative.diff().gt(0.0)
    relative_fade = relative.diff().lt(0.0)
    return base_long & relative_recovery & basket.gt(0.0), base_short & relative_fade & basket.lt(0.0)


def _two_evidence(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    base_long, base_short = _base_intrahour(frame)
    flow_long, flow_short = _flow_confirm(frame)
    absorb_long, absorb_short = _bar_absorption(frame)
    relative_long, relative_short = _relative_context(frame)
    return (
        base_long & (pd.DataFrame({"flow": flow_long, "absorb": absorb_long, "relative": relative_long}, index=frame.index).sum(axis=1).ge(2)),
        base_short & (pd.DataFrame({"flow": flow_short, "absorb": absorb_short, "relative": relative_short}, index=frame.index).sum(axis=1).ge(2)),
    )


@dataclass(frozen=True)
class TimingVariant:
    id: str
    mechanism: str
    evidence: str
    builder: Callable[[pd.DataFrame], tuple[pd.Series, pd.Series]]


VARIANTS = (
    TimingVariant("one_hour_setup_intrahour_reclaim_v1", "previous closed 1h liquidity level is swept and reclaimed inside next hour", "5m structural reclaim", _base_intrahour),
    TimingVariant("one_hour_setup_intrahour_flow_confirm_v1", "intrahour reclaim is confirmed by immediate taker-flow direction", "5m reclaim plus delta sign", _flow_confirm),
    TimingVariant("one_hour_setup_intrahour_absorption_v1", "intrahour reclaim occurs while bar-derived pressure is absorbed", "5m reclaim plus causal absorption percentile", _bar_absorption),
    TimingVariant("one_hour_setup_intrahour_large_flow_v1", "large aggressive flow fails at the 1h liquidity level", "5m reclaim plus 50k large-flow absorption", _large_flow),
    TimingVariant("one_hour_setup_intrahour_relative_v1", "local reclaim aligns with improving peer-relative context", "5m reclaim plus previous closed 1h relative context", _relative_context),
    TimingVariant("one_hour_setup_intrahour_two_evidence_v1", "reclaim requires two independent confirmations", "fixed structure plus two of flow/absorption/relative", _two_evidence),
)


def _split_stats(frame: pd.DataFrame, events: pd.Index, config: EventStudyConfig) -> dict[str, Any]:
    n = len(frame.index)
    if n == 0:
        empty = summarize_pnl(np.array([], dtype=float))
        return {"train_60": empty, "validation_20": empty, "holdout_20": empty}
    b1, b2 = frame.index[int(n * 0.60)], frame.index[int(n * 0.80)]
    return {
        "train_60": summarize_pnl(pnl_for_events(frame, events[events < b1], config)),
        "validation_20": summarize_pnl(pnl_for_events(frame, events[(events >= b1) & (events < b2)], config)),
        "holdout_20": summarize_pnl(pnl_for_events(frame, events[events >= b2], config)),
    }


def score(frame: pd.DataFrame, signal: pd.Series, *, side: str, horizon: int, random_runs: int, monte_carlo_runs: int, heavy_checks: bool = True) -> dict[str, Any]:
    signal = signal.reindex(frame.index).fillna(False).astype(bool)
    raw_events = event_index(frame, signal, horizon)
    events = non_overlapping_event_index(frame, signal, horizon)
    executable = pd.Series(False, index=frame.index, dtype=bool)
    executable.loc[events] = True
    config = EventStudyConfig(
        horizon=horizon,
        side=side,
        random_runs=random_runs,
        cost_model="dynamic" if heavy_checks else "fixed20",
    )
    pnl = pnl_for_events(frame, events, config)
    metrics = summarize_pnl(pnl)
    costs = pd.to_numeric(cost_series(frame, config).reindex(events), errors="coerce").dropna()
    split = _split_stats(frame, events, config)
    recent_events = events[events >= frame.index.max() - pd.Timedelta(days=120)]
    recent = summarize_pnl(pnl_for_events(frame, recent_events, config))
    shifted = shifted_controls(frame, executable, config) if heavy_checks else {"status": "SKIPPED_FAST_SCREEN"}
    random = random_controls(frame, executable, config) if heavy_checks else {"status": "SKIPPED_FAST_SCREEN"}
    random_p50 = (random.get("total_pnl_bps") or {}).get("p50") if isinstance(random, dict) else None
    shifted_totals = [
        float(item["total_pnl_bps"])
        for item in shifted.values()
        if isinstance(item, dict) and item.get("total_pnl_bps") is not None
    ]
    stress = _scenario_stress(pnl, costs)
    walk = _walk_forward(frame, executable, config, folds=3) if heavy_checks else {"status": "SKIPPED_FAST_SCREEN", "positive_fold_count": 0}
    mc = _monte_carlo(pnl, runs=monte_carlo_runs) if heavy_checks else {"status": "SKIPPED_FAST_SCREEN", "terminal_positive_rate": 0.0}
    gates = {
        "closed_trades": metrics.get("trades", 0),
        "profit_factor": metrics.get("profit_factor"),
        "recent_120d_pnl_pct": float(recent.get("total_pnl_bps") or -np.inf) / 100.0,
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
        "raw_signal_events": int(len(raw_events)),
        "non_overlapping_events": int(len(events)),
        "metrics": metrics,
        "recent_120d": recent,
        "chronological_splits": split,
        "mfe_mae": _path_metrics(frame, events, side, horizon),
        "fee_slippage": {"dynamic_cost_median_bps": float(costs.median()) if len(costs) else None, "dynamic_cost_p90_bps": float(costs.quantile(0.90)) if len(costs) else None},
        "walk_forward": walk,
        "monte_carlo": mc,
        "scenario_stress": stress,
        "large_move_recall": _large_move_recall(frame, executable, horizon),
        "shifted_controls": shifted,
        "random_controls": random,
        "validation_gates": {"metrics": gates, "decision": evaluate_validation_gates(gates, gate_set="standard_5m_v1")},
        "heavy_checks": bool(heavy_checks),
    }


def run_lab(
    *,
    symbols: tuple[str, ...] = SYMBOLS,
    data_dir: str | Path = "data/historical",
    micro_dir: str | Path = "data/microstructure",
    futures_dir: str | Path = "data/futures_context",
    random_runs: int = DEFAULT_RANDOM_RUNS,
    monte_carlo_runs: int = DEFAULT_MONTE_CARLO_RUNS,
    horizon_hours: tuple[int, ...] = HORIZON_HOURS,
    start: str | None = None,
    end: str | None = None,
    lookback_days: int | None = PRIMARY_LOOKBACK_DAYS,
    heavy_checks: bool = True,
) -> dict[str, Any]:
    hourly_raw = build_cross_asset_frames(symbols, timeframe="1h", data_dir=data_dir, micro_dir=micro_dir, futures_dir=futures_dir)
    hourly, window = resolve_research_window(hourly_raw, start=start, end=end, lookback_days=lookback_days)
    minute_raw = build_cross_asset_frames(symbols, timeframe="5m", data_dir=data_dir, micro_dir=micro_dir, futures_dir=futures_dir)
    reports: list[dict[str, Any]] = []
    for symbol in symbols:
        if symbol not in hourly or symbol not in minute_raw:
            continue
        hour_frame = prepare_frame(hourly[symbol])
        minute = minute_raw[symbol].loc[(minute_raw[symbol].index >= window["start"]) & (minute_raw[symbol].index <= window["end"] + pd.Timedelta(hours=1))].copy()
        minute = prepare_frame(minute)
        frame = merge_closed_hour_context(minute, hour_frame)
        for variant in VARIANTS:
            long_signal, short_signal = variant.builder(frame)
            for side, signal in (("LONG", long_signal), ("SHORT", short_signal)):
                for hours in horizon_hours:
                    horizon = int(hours * 12)
                    result = score(frame, signal, side=side, horizon=horizon, random_runs=random_runs, monte_carlo_runs=monte_carlo_runs, heavy_checks=heavy_checks)
                    result.update({"variant": variant.id, "mechanism": variant.mechanism, "evidence": variant.evidence, "symbol": symbol, "timeframe": "5m_trigger_1h_setup", "side": side, "horizon_hours": hours, "horizon_bars": horizon})
                    reports.append(result)
    rankings: list[dict[str, Any]] = []
    for variant in VARIANTS:
        for side in ("LONG", "SHORT"):
            for hours in horizon_hours:
                rows = [r for r in reports if r["variant"] == variant.id and r["side"] == side and r["horizon_hours"] == hours]
                holdout_positive = sum((r["chronological_splits"]["holdout_20"].get("total_pnl_bps") or 0.0) > 0.0 for r in rows)
                recent_positive = sum((r["recent_120d"].get("total_pnl_bps") or 0.0) > 0.0 for r in rows)
                controls = sum(bool(r["validation_gates"]["metrics"].get("shifted_random_control_lift")) for r in rows)
                pfs = [r["metrics"].get("profit_factor") for r in rows if r["metrics"].get("profit_factor") is not None]
                rankings.append({"variant": variant.id, "side": side, "horizon_hours": hours, "symbol_count": len(rows), "holdout_positive_symbols": holdout_positive, "recent_positive_symbols": recent_positive, "control_pass_symbols": controls, "mean_profit_factor": float(np.mean(pfs)) if pfs else None, "portfolio_research_candidate": bool(len(rows) == len(symbols) and holdout_positive >= 2 and recent_positive >= 2 and controls >= 2)})
    context_quality = {}
    for symbol in symbols:
        if symbol in minute_raw:
            part = minute_raw[symbol].loc[(minute_raw[symbol].index >= window["start"]) & (minute_raw[symbol].index <= window["end"] + pd.Timedelta(hours=1))]
            context_quality[symbol] = {"rows": int(len(part)), "agg_flow_ready_ratio": float(part.get("agg_delta_ratio", pd.Series(np.nan, index=part.index)).notna().mean()), "bar_flow_ready_ratio": float(part[[c for c in ("delta_ratio", "taker_buy_ratio") if c in part]].notna().all(axis=1).mean()) if all(c in part for c in ("delta_ratio", "taker_buy_ratio")) else 0.0}
    for row in rankings:
        # The 5m large-aggTrade history is currently only a partial tail.  A
        # large-flow trigger cannot be called portable or portfolio-eligible
        # while its required context is missing for most of the 730d window.
        if "large_flow" in row["variant"]:
            ready = all(context_quality.get(symbol, {}).get("agg_flow_ready_ratio", 0.0) >= 0.80 for symbol in symbols)
            row["required_context_gate"] = "5m_agg_flow_coverage_ge_80pct"
            row["context_gate_pass"] = bool(ready)
            row["portfolio_research_candidate"] = bool(row["portfolio_research_candidate"] and ready)
        else:
            row["required_context_gate"] = "price_and_bar_flow_context"
            row["context_gate_pass"] = True
    return {"schema_version": "one_hour_setup_5m_timing_lab_v1", "report": "1h_structure_5m_trigger_timing_research", "research_only": True, "live_promotion": False, "strategy_candidate_generation": False, "symbols": list(symbols), "timeframe": "5m_trigger_1h_setup", "date_window": window, "primary_window_policy": "latest_common_1h_window_default_730_days", "causal_policy": "previous_closed_1h_context_5m_trigger_next_5m_open", "context_quality": context_quality, "variants": [{"id": v.id, "mechanism": v.mechanism, "evidence": v.evidence} for v in VARIANTS], "reports": reports, "rankings": rankings, "promotion_status": "NO_PROMOTION_RESEARCH_ONLY"}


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
    parser.add_argument("--save", default="analysis/reports/one_hour_setup_5m_timing_lab_730d_v1.json")
    parser.add_argument("--random-runs", type=int, default=DEFAULT_RANDOM_RUNS)
    parser.add_argument("--monte-carlo-runs", type=int, default=DEFAULT_MONTE_CARLO_RUNS)
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--lookback-days", type=int, default=PRIMARY_LOOKBACK_DAYS)
    parser.add_argument("--horizon-hours", nargs="+", type=int, default=list(HORIZON_HOURS))
    parser.add_argument("--fast", action="store_true", help="skip shifted/random/walk-forward checks for a broad timing screen")
    parser.add_argument("--full-history", action="store_true")
    args = parser.parse_args()
    report = run_lab(random_runs=args.random_runs, monte_carlo_runs=args.monte_carlo_runs, horizon_hours=tuple(args.horizon_hours), start=args.start, end=args.end, lookback_days=None if args.full_history else args.lookback_days, heavy_checks=not args.fast)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {path} | reports={len(report['reports'])}")
    for row in sorted(report["rankings"], key=lambda item: (item["portfolio_research_candidate"], item["control_pass_symbols"], item["holdout_positive_symbols"], item["mean_profit_factor"] or -np.inf), reverse=True)[:12]:
        print(f"{row['variant']} {row['side']} h={row['horizon_hours']} | holdout={row['holdout_positive_symbols']}/{row['symbol_count']} recent={row['recent_positive_symbols']}/{row['symbol_count']} controls={row['control_pass_symbols']}/{row['symbol_count']} pf={row['mean_profit_factor']} candidate={row['portfolio_research_candidate']}")


if __name__ == "__main__":
    main()
