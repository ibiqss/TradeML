# -*- coding: utf-8 -*-
"""Research-only gross-to-net cost sensitivity audit for one alpha family.

This is a diagnostic bridge between a family evaluator and the full backtest.
It deliberately uses fixed round-trip cost bands so the question
"does cost erase the gross relationship?" is separated from dynamic execution
assumptions. It never creates a candidate or changes a live registry.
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
from analysis.strategy_factory.alpha_families import DEFAULT_ALPHA_FAMILIES
from analysis.strategy_factory.context_contracts import CONTEXT_CONTRACTS
from analysis.strategy_factory.research_window import PRIMARY_LOOKBACK_DAYS, resolve_research_window
from analysis.strategy_factory.event_study_core import non_overlapping_event_index


COST_BANDS_BPS = (0.0, 5.0, 10.0, 15.0, 20.0, 30.0)


def _profit_factor(pnl: pd.Series) -> float | None:
    wins = float(pnl[pnl > 0.0].sum())
    losses = float(-pnl[pnl < 0.0].sum())
    if losses == 0.0:
        return None if wins == 0.0 else float("inf")
    return wins / losses


def _safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    return value


def _side_audit(frame: pd.DataFrame, decisions: pd.DataFrame, *, side: str, horizon: int) -> dict[str, Any]:
    signal = decisions["action"].eq("ENTER") & decisions["side"].eq(side)
    signal_events = int(signal.sum())
    events = non_overlapping_event_index(frame, signal, horizon)
    entry = pd.to_numeric(frame["open"].shift(-1), errors="coerce").reindex(events)
    exit_price = pd.to_numeric(frame["close"].shift(-horizon), errors="coerce").reindex(events)
    direction = 1.0 if side == "LONG" else -1.0
    gross = (((exit_price - entry) / entry) * 10000.0 * direction).replace([np.inf, -np.inf], np.nan).dropna()
    output: dict[str, Any] = {
        "raw_signal_events": signal_events,
        "non_overlapping_events": int(len(events)),
        "gross": {
            "total_bps": float(gross.sum()) if len(gross) else None,
            "mean_bps": float(gross.mean()) if len(gross) else None,
            "median_bps": float(gross.median()) if len(gross) else None,
            "profit_factor": _profit_factor(gross),
        },
        "cost_bands": {},
    }
    for cost in COST_BANDS_BPS:
        net = gross - cost
        output["cost_bands"][str(int(cost))] = {
            "cost_bps_round_trip": cost,
            "total_net_bps": float(net.sum()) if len(net) else None,
            "mean_net_bps": float(net.mean()) if len(net) else None,
            "profit_factor": _profit_factor(net),
            "positive_rate": float((net > 0.0).mean()) if len(net) else None,
        }
    return output


def run_audit(
    *,
    family: str = "trend_continuation",
    symbols: tuple[str, ...] = ("BTC", "ETH", "SOL"),
    horizon: int = 16,
    data_dir: str | Path = "data/historical",
    micro_dir: str | Path = "data/microstructure",
    futures_dir: str | Path = "data/futures_context",
    start: str | None = None,
    end: str | None = None,
    lookback_days: int | None = PRIMARY_LOOKBACK_DAYS,
) -> dict[str, Any]:
    if family not in CONTEXT_CONTRACTS:
        raise ValueError(f"unknown family: {family}")
    raw_frames = build_cross_asset_frames(
        symbols,
        timeframe="1h",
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
    family_map = {item.family_id: item for item in DEFAULT_ALPHA_FAMILIES}
    evaluator = family_map[family]
    result: dict[str, Any] = {
        "schema_version": "cost_sensitivity_audit_v1",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "family": family,
        "timeframe": "1h",
        "horizon_bars": horizon,
        "cost_bands_bps": list(COST_BANDS_BPS),
        "cost_model": "fixed_round_trip_diagnostic_not_execution_calibration",
        "date_window": date_window,
        "rows": {},
    }
    for symbol, frame in frames.items():
        decisions = evaluator.evaluate(frame, symbol=symbol, timeframe="1h", peer_frames=frames)
        result["rows"][symbol] = {
            side: _side_audit(frame, decisions, side=side, horizon=horizon)
            for side in ("LONG", "SHORT")
        }
    result["promotion_status"] = "NO_PROMOTION_RESEARCH_ONLY"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=sorted(CONTEXT_CONTRACTS), default="trend_continuation")
    parser.add_argument("--symbols", nargs="+", default=["BTC", "ETH", "SOL"])
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--micro-dir", default="data/microstructure")
    parser.add_argument("--futures-dir", default="data/futures_context")
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--lookback-days", type=int, default=PRIMARY_LOOKBACK_DAYS)
    parser.add_argument("--full-history", action="store_true", help="explicit diagnostic mode; never use for primary selection")
    parser.add_argument("--save", default="analysis/reports/trend_continuation_cost_sensitivity_730d_v1.json")
    args = parser.parse_args()
    report = run_audit(
        family=args.family,
        symbols=tuple(str(item).upper() for item in args.symbols),
        horizon=args.horizon,
        data_dir=args.data_dir,
        micro_dir=args.micro_dir,
        futures_dir=args.futures_dir,
        start=args.start,
        end=args.end,
        lookback_days=None if args.full_history else args.lookback_days,
    )
    target = Path(args.save)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"saved": str(target), "family": report["family"], "symbols": list(report["rows"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
