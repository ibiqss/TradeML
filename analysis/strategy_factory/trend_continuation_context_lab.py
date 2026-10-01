# -*- coding: utf-8 -*-
"""Focused, causal context audit for breakout-acceptance continuation.

This lab intentionally studies one mechanism only.  It does not search
threshold combinations.  It first measures whether optional context exists at
the event timestamp and whether it is associated with the subsequent
directional return.  Only then does it run one-context-at-a-time ablations.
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
from analysis.strategy_factory.event_study_core import (
    EventStudyConfig,
    cost_summary,
    event_index,
    non_overlapping_event_index,
    pnl_for_events,
    summarize_pnl,
)
from analysis.strategy_factory.research_window import PRIMARY_LOOKBACK_DAYS, resolve_research_window


COST_BANDS_BPS = (0.0, 10.0, 20.0, 30.0)


CONTEXT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "ema_slope",
        "columns": ("ema_50_slope_12_pct",),
        "rule": "directional",
        "source": "derived_from_price",
    },
    {
        "id": "relative_volume",
        "columns": ("rvol_20", "rvol_20"),
        "rule": "participation_ge_1",
        "source": "derived_from_price_volume",
    },
    {
        "id": "delta_flow",
        "columns": ("agg_delta_ratio", "delta_ratio"),
        "rule": "directional",
        "source": "aggtrades",
    },
    {
        "id": "funding",
        "columns": ("funding_rate",),
        "rule": "availability_only",
        "source": "funding_history",
    },
    {
        "id": "oi_change",
        "columns": ("oi_change_sum_open_interest", "oi_change_open_interest"),
        "rule": "expansion_ge_zero",
        "source": "open_interest",
    },
    {
        "id": "basis",
        "columns": ("basis_pct",),
        "rule": "availability_only",
        "source": "mark_index",
    },
    {
        "id": "premium",
        "columns": ("premium_index_close",),
        "rule": "availability_only",
        "source": "premium_index",
    },
    {
        "id": "relative_strength",
        "columns": ("relative_strength_z_96",),
        "rule": "directional",
        "source": "cross_asset_price",
    },
)


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def _bars_since(mask: pd.Series) -> pd.Series:
    values = np.arange(len(mask), dtype=float)
    markers = pd.Series(np.where(mask.fillna(False).to_numpy(), values, np.nan), index=mask.index)
    return pd.Series(values, index=mask.index) - markers.ffill()


def _choose_column(frame: pd.DataFrame, columns: tuple[str, ...]) -> str | None:
    for column in columns:
        if column in frame.columns and _numeric(frame, column).notna().any():
            return column
    return None


def _base_signals(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    close = _numeric(frame, "close")
    prior_high = _numeric(frame, "prior_high_20")
    prior_low = _numeric(frame, "prior_low_20")
    location = _numeric(frame, "close_location_pct")
    body = _numeric(frame, "body_to_range")
    distance = _numeric(frame, "pa_breakout_distance_atr")
    long_signal = (
        close.gt(prior_high)
        & location.ge(0.55)
        & body.ge(0.50)
        & distance.between(0.0, 1.50)
    )
    short_signal = (
        close.lt(prior_low)
        & location.le(0.45)
        & body.ge(0.50)
        & distance.between(0.0, 1.50)
    )
    return long_signal.fillna(False), short_signal.fillna(False)


def _pullback_reclaim_signals(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Structural reclaim after a recent breakout, without flow gating."""

    close = _numeric(frame, "close")
    low = _numeric(frame, "low")
    high = _numeric(frame, "high")
    atr = _numeric(frame, "pa_atr")
    location = _numeric(frame, "pa_close_location")
    body = _numeric(frame, "pa_body_to_range")
    breakout_up = frame.get("pa_breakout_up", pd.Series(False, index=frame.index)).astype(bool)
    breakout_down = frame.get("pa_breakout_down", pd.Series(False, index=frame.index)).astype(bool)
    level_up = _numeric(frame, "pa_breakout_level_up")
    level_down = _numeric(frame, "pa_breakout_level_down")
    recent_up = _bars_since(breakout_up).between(1, 6)
    recent_down = _bars_since(breakout_down).between(1, 6)
    long_signal = (
        recent_up
        & low.le(level_up + 0.60 * atr)
        & close.gt(level_up)
        & location.ge(0.55)
        & body.ge(0.45)
    )
    short_signal = (
        recent_down
        & high.ge(level_down - 0.60 * atr)
        & close.lt(level_down)
        & location.le(0.45)
        & body.ge(0.45)
    )
    return long_signal.fillna(False), short_signal.fillna(False)


def _base_signal_variants(frame: pd.DataFrame) -> dict[str, tuple[pd.Series, pd.Series]]:
    return {
        "fresh_breakout_acceptance": _base_signals(frame),
        "breakout_pullback_reclaim": _pullback_reclaim_signals(frame),
    }


def _context_mask(frame: pd.DataFrame, spec: dict[str, Any], side: str, column: str | None) -> pd.Series:
    if column is None:
        return pd.Series(False, index=frame.index, dtype=bool)
    value = _numeric(frame, column)
    if spec["rule"] == "directional":
        return value.ge(0.0) if side == "LONG" else value.le(0.0)
    if spec["rule"] == "participation_ge_1":
        return value.ge(1.0)
    if spec["rule"] == "expansion_ge_zero":
        return value.ge(0.0)
    return value.notna()


def _gross_pnl(frame: pd.DataFrame, events: pd.Index, side: str, horizon: int) -> np.ndarray:
    entry = _numeric(frame, "open").shift(-1).reindex(events).to_numpy(dtype=float)
    exit_price = _numeric(frame, "close").shift(-horizon).reindex(events).to_numpy(dtype=float)
    direction = 1.0 if side == "LONG" else -1.0
    values = (exit_price - entry) / entry * 10000.0 * direction
    return values[np.isfinite(values)]


def _fixed_cost_metrics(gross: np.ndarray, cost_bps: float) -> dict[str, Any]:
    values = pd.Series(gross, dtype=float)
    net = values - float(cost_bps)
    wins = float(net[net > 0.0].sum())
    losses = float(-net[net < 0.0].sum())
    return {
        "events": int(len(net)),
        "cost_bps_round_trip": float(cost_bps),
        "gross_mean_bps": float(values.mean()) if len(values) else None,
        "net_total_bps": float(net.sum()) if len(net) else None,
        "net_mean_bps": float(net.mean()) if len(net) else None,
        "profit_factor": wins / losses if losses else (None if wins == 0.0 else None),
        "positive_rate": float((net > 0.0).mean()) if len(net) else None,
    }


def _split_metrics(
    frame: pd.DataFrame,
    events: pd.Index,
    gross: np.ndarray,
    net: np.ndarray,
) -> dict[str, Any]:
    """Report chronological train/validation/holdout event economics."""

    if len(events) != len(gross) or len(events) != len(net):
        raise ValueError("event and pnl arrays must remain aligned")
    split_one = frame.index[int(len(frame.index) * 0.60)]
    split_two = frame.index[int(len(frame.index) * 0.80)]
    output: dict[str, Any] = {}
    event_series = pd.Series(events)
    for name, mask in (
        ("train", event_series < split_one),
        ("validation", (event_series >= split_one) & (event_series < split_two)),
        ("holdout", event_series >= split_two),
    ):
        positions = np.flatnonzero(mask.to_numpy())
        gross_part = gross[positions]
        net_part = net[positions]
        output[name] = {
            "events": int(len(positions)),
            "dynamic_cost_metrics": summarize_pnl(net_part),
            "fixed_cost_bands": {
                str(int(cost)): _fixed_cost_metrics(gross_part, cost) for cost in COST_BANDS_BPS
            },
        }
    return output


def _event_series(frame: pd.DataFrame, events: pd.Index, side: str, horizon: int) -> tuple[pd.Index, np.ndarray, np.ndarray]:
    config = EventStudyConfig(horizon=horizon, side=side, random_runs=0)
    net = pnl_for_events(frame, events, config)
    gross = _gross_pnl(frame, events[: len(net)], side, horizon)
    aligned_events = events[: len(gross)]
    return aligned_events, gross, net[: len(gross)]


def _association(values: pd.Series, gross: np.ndarray, net: np.ndarray, *, seed: int, permutations: int) -> dict[str, Any]:
    clean = pd.DataFrame({"value": values.to_numpy(dtype=float), "gross": gross, "net": net}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 20:
        return {"sample": int(len(clean)), "status": "INSUFFICIENT_CONTEXT_EVENTS"}
    train_count = max(10, int(len(clean) * 0.70))
    train = clean.iloc[:train_count]
    low_cut, high_cut = train["value"].quantile([0.20, 0.80]).tolist()
    low = clean[clean["value"] <= low_cut]
    high = clean[clean["value"] >= high_cut]
    value_rank = clean["value"].rank(method="average")
    net_rank = clean["net"].rank(method="average")
    correlation = float(value_rank.corr(net_rank))
    rng = np.random.default_rng(seed)
    observed = abs(correlation)
    permuted = []
    net_values = clean["net"].to_numpy(dtype=float)
    value_values = clean["value"].to_numpy(dtype=float)
    for _ in range(permutations):
        perm_net_rank = pd.Series(rng.permutation(net_values)).rank(method="average")
        permuted.append(abs(float(value_rank.corr(perm_net_rank))))
    return {
        "sample": int(len(clean)),
        "value_p20_train": float(low_cut),
        "value_p80_train": float(high_cut),
        "low_net_mean_bps": float(low["net"].mean()) if len(low) else None,
        "high_net_mean_bps": float(high["net"].mean()) if len(high) else None,
        "low_gross_mean_bps": float(low["gross"].mean()) if len(low) else None,
        "high_gross_mean_bps": float(high["gross"].mean()) if len(high) else None,
        "high_minus_low_net_bps": float(high["net"].mean() - low["net"].mean()) if len(low) and len(high) else None,
        "spearman_value_net": correlation,
        "permutation_abs_corr_p90": float(np.quantile(permuted, 0.90)) if permuted else None,
        "permutation_abs_corr_exceedance": float(np.mean(np.asarray(permuted) >= observed)) if permuted else None,
    }


def _source_age(data_path: Path, target_index: pd.DatetimeIndex) -> dict[str, Any]:
    if not data_path.exists():
        return {"status": "SOURCE_MISSING", "path": str(data_path)}
    try:
        source = pd.read_parquet(data_path)
        raw_index = source["timestamp"] if "timestamp" in source.columns else source.index
        source_index = pd.DatetimeIndex(pd.to_datetime(raw_index, errors="coerce", utc=True)).tz_localize(None)
        source_index = pd.DatetimeIndex(source_index.dropna()).drop_duplicates().sort_values()
    except (ImportError, OSError, ValueError):
        return {"status": "SOURCE_UNREADABLE", "path": str(data_path)}
    if len(source_index) == 0:
        return {"status": "SOURCE_EMPTY", "path": str(data_path)}
    target = pd.DatetimeIndex(target_index).tz_localize(None)
    positions = source_index.searchsorted(target, side="right") - 1
    valid = positions >= 0
    ages = (target[valid] - source_index.take(positions[valid])).total_seconds() / 3600.0
    return {
        "status": "OK",
        "path": str(data_path),
        "source_start": source_index.min(),
        "source_end": source_index.max(),
        "covered_fraction": float(valid.mean()) if len(valid) else 0.0,
        "age_hours_p50": float(np.quantile(ages, 0.50)) if len(ages) else None,
        "age_hours_p90": float(np.quantile(ages, 0.90)) if len(ages) else None,
        "age_hours_max": float(np.max(ages)) if len(ages) else None,
    }


def _source_path(spec_id: str, symbol: str, timeframe: str, futures_dir: Path, micro_dir: Path) -> Path | None:
    key = f"{symbol.upper()}USDT"
    if spec_id == "delta_flow":
        return micro_dir / f"{key}_aggtrades_{timeframe}.parquet"
    if spec_id == "funding":
        return futures_dir / f"{key}_funding.parquet"
    if spec_id == "oi_change":
        return futures_dir / f"{key}_open_interest_{timeframe}.parquet"
    if spec_id == "basis":
        return futures_dir / f"{key}_mark_price_1h.parquet"
    if spec_id == "premium":
        return futures_dir / f"{key}_premium_index_1h.parquet"
    return None


def _evaluate_context(
    frame: pd.DataFrame,
    signal: pd.Series,
    *,
    side: str,
    horizon: int,
    spec: dict[str, Any],
    symbol: str,
    timeframe: str,
    futures_dir: Path,
    micro_dir: Path,
    permutations: int,
) -> dict[str, Any]:
    column = _choose_column(frame, spec["columns"])
    value = _numeric(frame, column) if column else pd.Series(np.nan, index=frame.index, dtype=float)
    base_events = non_overlapping_event_index(frame, signal, horizon)
    event_index_used, base_gross, base_net = _event_series(frame, base_events, side, horizon)
    context_values = value.reindex(event_index_used)
    available = context_values.notna()
    filtered_signal = signal & _context_mask(frame, spec, side, column)
    filtered_events = non_overlapping_event_index(frame, filtered_signal, horizon)
    filtered_index, filtered_gross, filtered_net = _event_series(frame, filtered_events, side, horizon)
    config = EventStudyConfig(horizon=horizon, side=side, random_runs=0)
    source_path = _source_path(spec["id"], symbol, timeframe, futures_dir, micro_dir)
    return {
        "context": spec["id"],
        "column": column,
        "rule": spec["rule"],
        "source": spec["source"],
        "all_bar_coverage": float(value.notna().mean()),
        "base_event_count": int(len(event_index_used)),
        "base_event_coverage": float(available.mean()) if len(available) else 0.0,
        "filtered_event_count": int(len(filtered_index)),
        "base_metrics": summarize_pnl(base_net),
        "filtered_metrics": summarize_pnl(filtered_net),
        "base_fixed_cost_bands": {
            str(int(cost)): _fixed_cost_metrics(base_gross, cost) for cost in COST_BANDS_BPS
        },
        "filtered_fixed_cost_bands": {
            str(int(cost)): _fixed_cost_metrics(filtered_gross, cost) for cost in COST_BANDS_BPS
        },
        "base_split_metrics": _split_metrics(frame, event_index_used, base_gross, base_net),
        "filtered_split_metrics": _split_metrics(frame, filtered_index, filtered_gross, filtered_net),
        "filtered_costs": cost_summary(frame, filtered_events, config),
        "association": _association(context_values[available], base_gross[available.to_numpy()], base_net[available.to_numpy()], seed=20260822, permutations=permutations) if available.any() else {"sample": 0, "status": "NO_CONTEXT_EVENTS"},
        "source_age": _source_age(source_path, frame.index) if source_path else {"status": "DERIVED_OR_CROSS_ASSET"},
    }


def run_lab(
    *,
    symbols: tuple[str, ...] = ("BTC", "ETH", "SOL"),
    timeframes: tuple[str, ...] = ("1h",),
    data_dir: str | Path = "data/historical",
    micro_dir: str | Path = "data/microstructure",
    futures_dir: str | Path = "data/futures_context",
    permutations: int = 100,
    start: str | None = None,
    end: str | None = None,
    lookback_days: int | None = PRIMARY_LOOKBACK_DAYS,
) -> dict[str, Any]:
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
        horizon = 16 if timeframe == "1h" else 96
        for symbol, frame in frames.items():
            for archetype, (long_signal, short_signal) in _base_signal_variants(frame).items():
                for side, signal in (("LONG", long_signal), ("SHORT", short_signal)):
                    base_events = non_overlapping_event_index(frame, signal, horizon)
                    base_index, _, base_net = _event_series(frame, base_events, side, horizon)
                    base_config = EventStudyConfig(horizon=horizon, side=side, random_runs=0)
                    reports.append({
                        "symbol": symbol,
                        "timeframe": timeframe,
                        "side": side,
                        "archetype": archetype,
                        "mechanism": "breakout_acceptance_continuation",
                        "base_signal": {
                            "raw_events": int(len(event_index(frame, signal, horizon))),
                            "non_overlapping_events": int(len(base_index)),
                            "metrics": summarize_pnl(base_net),
                            "costs": cost_summary(frame, base_events, base_config),
                        },
                        "contexts": [
                            _evaluate_context(
                                frame,
                                signal,
                                side=side,
                                horizon=horizon,
                                spec=spec,
                                symbol=symbol,
                                timeframe=timeframe,
                                futures_dir=Path(futures_dir),
                                micro_dir=Path(micro_dir),
                                permutations=permutations,
                            )
                            for spec in CONTEXT_SPECS
                        ],
                    })
    return {
        "schema_version": "trend_continuation_context_lab_v1",
        "mechanism": "breakout_acceptance_continuation",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "symbols": list(symbols),
        "timeframes": list(timeframes),
        "horizon_bars": {"1h": 16, "5m": 96},
        "archetypes": ["fresh_breakout_acceptance", "breakout_pullback_reclaim"],
        "search_policy": "one_mechanism_one_context_ablation_no_optimizer",
        "date_windows": date_windows,
        "cost_bands_bps": list(COST_BANDS_BPS),
        "primary_window_policy": "latest_common_window_default_730_days",
        "context_specs": list(CONTEXT_SPECS),
        "reports": reports,
        "promotion_status": "NO_PROMOTION_RESEARCH_ONLY",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=["BTC", "ETH", "SOL"])
    parser.add_argument("--timeframes", nargs="+", default=["1h"])
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--micro-dir", default="data/microstructure")
    parser.add_argument("--futures-dir", default="data/futures_context")
    parser.add_argument("--permutations", type=int, default=100)
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--lookback-days", type=int, default=PRIMARY_LOOKBACK_DAYS)
    parser.add_argument("--full-history", action="store_true", help="explicit diagnostic mode; never use for primary selection")
    parser.add_argument("--save", default="analysis/reports/trend_continuation_context_lab_v1.json")
    args = parser.parse_args()
    report = run_lab(
        symbols=tuple(str(item).upper() for item in args.symbols),
        timeframes=tuple(args.timeframes),
        data_dir=args.data_dir,
        micro_dir=args.micro_dir,
        futures_dir=args.futures_dir,
        permutations=args.permutations,
        start=args.start,
        end=args.end,
        lookback_days=None if args.full_history else args.lookback_days,
    )
    target = Path(args.save)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(_json_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"saved": str(target), "reports": len(report["reports"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
