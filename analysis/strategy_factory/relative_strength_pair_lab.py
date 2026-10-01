# -*- coding: utf-8 -*-
"""Research cross-sectional BTC/ETH/SOL relative-strength pair alpha.

The mechanism is intentionally different from a directional BTC signal: at a
closed 1h candle, the strongest and weakest member of the three-coin basket
are selected, then a dollar-neutral pair is entered on the next hour open.
Both momentum (long leader/short laggard) and reversion (the inverse) are
pre-registered.  No coin, threshold, or live configuration is selected from
the result; this is a research-only edge test.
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
from analysis.strategy_factory.research_window import PRIMARY_LOOKBACK_DAYS, resolve_research_window


SYMBOLS = ("BTC", "ETH", "SOL")
LOOKBACKS = (12, 24, 48, 96)
HORIZONS = (4, 8, 12, 24)
SHIFT_BARS = (-8, -4, -2, -1, 1, 2, 4, 8)
PAIR_COST_BPS = 20.0
PAIR_STRESS_COST_BPS = 30.0


@dataclass(frozen=True)
class PairSpec:
    lookback: int
    mode: str
    spread_quantile: float = 0.60
    spread_window: int = 240


PAIR_SPECS = tuple(
    PairSpec(lookback=lookback, mode=mode)
    for lookback in LOOKBACKS
    for mode in ("momentum", "reversion")
)


def _summary(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return {"trades": 0, "gross_bps": None, "net_bps": None, "avg_net_bps": None, "profit_factor": None, "win_rate": None, "max_drawdown_bps": None}
    wins = values[values > 0]
    losses = values[values < 0]
    equity = np.cumsum(values)
    drawdown = np.maximum.accumulate(equity) - equity
    return {
        "trades": int(len(values)),
        "gross_bps": None,
        "net_bps": float(values.sum()),
        "avg_net_bps": float(values.mean()),
        "profit_factor": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
        "win_rate": float((values > 0).mean()),
        "max_drawdown_bps": float(drawdown.max()) if len(drawdown) else 0.0,
    }


def _non_overlapping(index: pd.DatetimeIndex, mask: pd.Series, horizon: int) -> pd.Index:
    positions = np.flatnonzero(mask.reindex(index).fillna(False).astype(bool).to_numpy())
    kept: list[int] = []
    last_exit = -1
    for position in positions:
        if position <= last_exit or position + horizon >= len(index):
            continue
        kept.append(int(position))
        last_exit = int(position) + int(horizon)
    return index[kept]


def _pair_table(frames: dict[str, pd.DataFrame], symbols: tuple[str, ...], lookback: int, spread_quantile: float, spread_window: int) -> pd.DataFrame:
    closes = pd.DataFrame({symbol: pd.to_numeric(frames[symbol]["close"], errors="coerce") for symbol in symbols}).dropna(how="any")
    returns = closes.pct_change(lookback).dropna(how="any")
    leaders = returns.idxmax(axis=1)
    laggards = returns.idxmin(axis=1)
    spread = returns.max(axis=1) - returns.min(axis=1)
    threshold = spread.rolling(spread_window, min_periods=max(48, spread_window // 3)).quantile(spread_quantile).shift(1)
    usable = leaders.ne(laggards) & spread.ge(threshold) & returns.notna().all(axis=1)
    return pd.DataFrame({"leader": leaders.where(usable), "laggard": laggards.where(usable), "spread": spread, "eligible": usable}, index=closes.index)


def _events(table: pd.DataFrame, horizon: int, mode: str) -> pd.Index:
    # Every selected timestamp carries the current rank assignment.  The
    # assignment is recomputed at the timestamp for shifted/random controls;
    # controls therefore test timing, not stale pair labels.
    return _non_overlapping(table.index, table["eligible"], horizon)


def _pair_returns(frames: dict[str, pd.DataFrame], table: pd.DataFrame, events: pd.Index, horizon: int, mode: str, cost_bps: float) -> tuple[np.ndarray, np.ndarray]:
    rows: list[float] = []
    gross: list[float] = []
    aligned = {
        symbol: frames[symbol].reindex(table.index)
        for symbol in frames
    }
    for timestamp in events:
        position = table.index.get_loc(timestamp)
        entry_position = position + 1
        exit_position = position + horizon
        if exit_position >= len(table.index):
            continue
        leader = str(table.at[timestamp, "leader"])
        laggard = str(table.at[timestamp, "laggard"])
        if leader not in frames or laggard not in frames:
            continue
        leader_frame = aligned[leader]
        laggard_frame = aligned[laggard]
        leader_entry = float(leader_frame["open"].iloc[entry_position])
        laggard_entry = float(laggard_frame["open"].iloc[entry_position])
        leader_exit = float(leader_frame["close"].iloc[exit_position])
        laggard_exit = float(laggard_frame["close"].iloc[exit_position])
        if not all(np.isfinite([leader_entry, laggard_entry, leader_exit, laggard_exit])):
            continue
        leader_return = (leader_exit / leader_entry - 1.0) * 10000.0
        laggard_return = (laggard_exit / laggard_entry - 1.0) * 10000.0
        gross_value = (leader_return - laggard_return) * 0.5 if mode == "momentum" else (laggard_return - leader_return) * 0.5
        gross.append(float(gross_value))
        rows.append(float(gross_value - cost_bps))
    return np.asarray(rows, dtype=float), np.asarray(gross, dtype=float)


def _split(index: pd.DatetimeIndex, events: pd.Index, values: np.ndarray) -> dict[str, Any]:
    if len(events) != len(values) or len(index) == 0:
        empty = _summary(np.array([], dtype=float))
        return {"train_60": empty, "validation_20": empty, "holdout_20": empty}
    b1, b2 = index[int(len(index) * 0.60)], index[int(len(index) * 0.80)]
    event_values = pd.Series(values, index=events)
    return {
        "train_60": _summary(event_values[event_values.index < b1].to_numpy(dtype=float)),
        "validation_20": _summary(event_values[(event_values.index >= b1) & (event_values.index < b2)].to_numpy(dtype=float)),
        "holdout_20": _summary(event_values[event_values.index >= b2].to_numpy(dtype=float)),
    }


def _score(frames: dict[str, pd.DataFrame], table: pd.DataFrame, *, horizon: int, mode: str, random_runs: int = 100, heavy_checks: bool = True) -> dict[str, Any]:
    events = _events(table, horizon, mode)
    net, gross = _pair_returns(frames, table, events, horizon, mode, PAIR_COST_BPS)
    used_events = events[: len(net)]
    recent = used_events[used_events >= table.index.max() - pd.Timedelta(days=120)]
    recent_values = net[-len(recent):] if len(recent) else np.array([], dtype=float)
    # Use event positions rather than a shifted PnL vector so pair labels are
    # recomputed at every control timestamp.
    shifted: dict[str, Any] = {}
    signal = table["eligible"].fillna(False).astype(bool)
    if heavy_checks:
        for shift in SHIFT_BARS:
            shifted_signal = signal.shift(shift).fillna(False)
            shifted_events = _non_overlapping(table.index, shifted_signal, horizon)
            shifted_net, _ = _pair_returns(frames, table, shifted_events, horizon, mode, PAIR_COST_BPS)
            shifted[str(shift)] = _summary(shifted_net)
    eligible = table.index[table["eligible"].fillna(False).astype(bool)]
    rng = np.random.default_rng(20260823)
    random_totals: list[float] = []
    if heavy_checks and len(eligible) > len(used_events) and len(used_events) > 0:
        for _ in range(max(0, int(random_runs))):
            sampled = pd.Index(rng.choice(eligible.to_numpy(), size=len(used_events), replace=False)).sort_values()
            sampled_net, _ = _pair_returns(frames, table, sampled, horizon, mode, PAIR_COST_BPS)
            random_totals.append(float(sampled_net.sum()))
    actual_total = float(net.sum()) if len(net) else 0.0
    random_p90 = float(np.quantile(random_totals, 0.90)) if random_totals else None
    shifted_totals = [float(item["net_bps"]) for item in shifted.values() if item.get("net_bps") is not None]
    stress_net = gross - PAIR_STRESS_COST_BPS
    return {
        "signal_events": int(len(events)),
        "trades": int(len(net)),
        "metrics": {**_summary(net), "gross_bps": float(gross.sum()) if len(gross) else None},
        "recent_120d": _summary(recent_values),
        "chronological_splits": _split(table.index, used_events, net),
        "cost_sensitivity": {"gross_bps": float(gross.sum()) if len(gross) else None, "net_20bps": float(net.sum()) if len(net) else None, "net_30bps": float(stress_net.sum()) if len(stress_net) else None},
        "shifted_controls": shifted,
        "random_control_total_p90_bps": random_p90,
        "random_control_runs": int(len(random_totals)),
        "control_lift": bool(random_p90 is not None and actual_total > random_p90 and (not shifted_totals or actual_total > max(shifted_totals))),
        "heavy_checks": bool(heavy_checks),
        "pair_construction": "long_leader_short_laggard" if mode == "momentum" else "long_laggard_short_leader",
    }


def run_lab(*, symbols: tuple[str, ...] = SYMBOLS, data_dir: str | Path = "data/historical", micro_dir: str | Path = "data/microstructure", futures_dir: str | Path = "data/futures_context", random_runs: int = 100, lookbacks: tuple[int, ...] = LOOKBACKS, horizons: tuple[int, ...] = HORIZONS, start: str | None = None, end: str | None = None, lookback_days: int | None = PRIMARY_LOOKBACK_DAYS, heavy_checks: bool = True) -> dict[str, Any]:
    raw = build_cross_asset_frames(symbols, timeframe="1h", data_dir=data_dir, micro_dir=micro_dir, futures_dir=futures_dir)
    frames, window = resolve_research_window(raw, start=start, end=end, lookback_days=lookback_days)
    if not all(symbol in frames for symbol in symbols):
        return {"schema_version": "relative_strength_pair_lab_1h_v1", "research_only": True, "promotion_status": "NO_PROMOTION_RESEARCH_ONLY", "error": "missing_symbol_frame", "symbols": list(symbols), "date_window": window}
    reports: list[dict[str, Any]] = []
    for spec in PAIR_SPECS:
        if spec.lookback not in lookbacks:
            continue
        table = _pair_table(frames, symbols, spec.lookback, spec.spread_quantile, spec.spread_window)
        for horizon in horizons:
            result = _score(frames, table, horizon=horizon, mode=spec.mode, random_runs=random_runs, heavy_checks=heavy_checks)
            result.update({"feature": "cross_sectional_relative_strength", "lookback_hours": spec.lookback, "spread_quantile": spec.spread_quantile, "spread_window": spec.spread_window, "mode": spec.mode, "horizon_hours": horizon, "timeframe": "1h"})
            reports.append(result)
    rankings: list[dict[str, Any]] = []
    for row in reports:
        splits = row["chronological_splits"]
        rankings.append({"lookback_hours": row["lookback_hours"], "mode": row["mode"], "horizon_hours": row["horizon_hours"], "trades": row["trades"], "net_20bps": row["metrics"]["net_bps"], "net_30bps": row["cost_sensitivity"]["net_30bps"], "holdout_net_20bps": splits["holdout_20"]["net_bps"], "recent_net_20bps": row["recent_120d"]["net_bps"], "control_lift": row["control_lift"], "research_lead": bool(row["trades"] >= 80 and (splits["holdout_20"]["net_bps"] or 0) > 0 and (row["recent_120d"]["net_bps"] or 0) > 0 and (row["cost_sensitivity"]["net_30bps"] or -np.inf) > 0 and row["control_lift"])})
    return {"schema_version": "relative_strength_pair_lab_1h_v1", "report": "cross_sectional_relative_strength_pair_research", "research_only": True, "live_promotion": False, "strategy_candidate_generation": False, "symbols": list(symbols), "timeframe": "1h", "date_window": window, "primary_window_policy": "latest_common_1h_window_default_730_days", "causal_policy": "closed_1h_rank_next_1h_open_pair", "pair_cost_bps": PAIR_COST_BPS, "pair_stress_cost_bps": PAIR_STRESS_COST_BPS, "reports": reports, "rankings": rankings, "promotion_status": "NO_PROMOTION_RESEARCH_ONLY"}


def _safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default="analysis/reports/relative_strength_pair_lab_1h_730d_v1.json")
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--lookbacks", nargs="+", type=int, default=list(LOOKBACKS))
    parser.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS))
    parser.add_argument("--lookback-days", type=int, default=PRIMARY_LOOKBACK_DAYS)
    parser.add_argument("--fast", action="store_true", help="skip timing/random controls for the broad mechanism screen")
    parser.add_argument("--start")
    parser.add_argument("--end")
    args = parser.parse_args()
    report = run_lab(random_runs=args.random_runs, lookbacks=tuple(args.lookbacks), horizons=tuple(args.horizons), start=args.start, end=args.end, lookback_days=args.lookback_days, heavy_checks=not args.fast)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {path} | reports={len(report.get('reports', []))}")
    for row in sorted(report.get("rankings", []), key=lambda item: (item["research_lead"], item["control_lift"], item["net_30bps"] or -np.inf), reverse=True)[:20]:
        print(f"lb={row['lookback_hours']} {row['mode']} h={row['horizon_hours']} | n={row['trades']} net20={row['net_20bps']} net30={row['net_30bps']} hold={row['holdout_net_20bps']} recent={row['recent_net_20bps']} controls={row['control_lift']} lead={row['research_lead']}")


if __name__ == "__main__":
    main()
