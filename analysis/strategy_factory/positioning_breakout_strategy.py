# -*- coding: utf-8 -*-
"""Independent positioning-conditioned breakout research.

This module is deliberately separate from the frozen 69k long core.  It owns
its mechanism, setup, trigger, confirmation, next-open entry and fixed
maturity exit.  It is a research artifact only: it never writes a candidate,
shadow bundle, active strategy or live configuration.

Mechanism
---------
An accepted range break with fresh participation can continue when positioning
is not already crowded.  A closed 5m bar must break a causal prior high, close
near its high, expand range/volume, and show positive OI change.  A rolling
positioning percentile is used only as a causal context gate; no full-sample
quantile is fitted.

The first implementation intentionally uses a fixed maturity exit.  This
keeps the entry mechanism and the exit mechanism explicit without allowing a
second optimisation layer to hide a weak alpha.  Structural stop/target
research, if warranted by this screen, is a separate experiment.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:  # package execution
    from .independent_5m_mechanism_screen import (
        _attach_cross_asset,
        _build_frame,
        _controls,
        _entry_state,
        _non_overlapping,
        _read_symbol,
        _summary,
        _trade_values,
    )
except ImportError:  # direct script execution
    from independent_5m_mechanism_screen import (  # type: ignore
        _attach_cross_asset,
        _build_frame,
        _controls,
        _entry_state,
        _non_overlapping,
        _read_symbol,
        _summary,
        _trade_values,
    )


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (48, 96, 192)
ROUND_TRIP_COST_BPS = 20.0
STRESS_EXTRA_COST_BPS = 20.0


def _families() -> list[dict[str, Any]]:
    """Small pre-registered grid; thresholds are fixed before evaluation."""

    families: list[dict[str, Any]] = []
    for lookback in (48, 288):
        for oi_floor in (0.005, 0.010, 0.020):
            for oi_pct_floor in (0.60, 0.80, 0.90):
                for crowd_low, crowd_high in ((0.30, 0.70), (0.40, 0.60)):
                    for expansion in (1.10, 1.35, 1.60):
                        for close_loc in (0.60, 0.70):
                            params = {
                                "lookback": lookback,
                                "oi_rise_6": oi_floor,
                                "oi_pct_floor": oi_pct_floor,
                                "crowd_low": crowd_low,
                                "crowd_high": crowd_high,
                                "range_expansion": expansion,
                                "close_loc": close_loc,
                            }
                            families.append(
                                {
                                    "family": "positioning_breakout_continuation",
                                    "side": "LONG",
                                    "params": params,
                                    "signal": lambda f, p=params: _entry_state(
                                        (f["close"] > f[f"prior_high{p['lookback']}"])
                                        & (f[f"range_expansion{p['lookback']}"] >= p["range_expansion"])
                                        & (f["close_loc"] >= p["close_loc"])
                                        & (f["body_ratio"] >= 0.45)
                                        & (f["vol_ratio48"] >= 1.0)
                                        & (f["oi_pct6"] >= p["oi_rise_6"])
                                        & (f["oi_pct6_pct288"] >= p["oi_pct_floor"])
                                        & f["crowd_pct288"].between(p["crowd_low"], p["crowd_high"])
                                        & (f["taker_ls"] >= 1.0)
                                    ),
                                }
                            )
    return families


def _pooled(
    frame_map: dict[str, pd.DataFrame],
    spec: dict[str, Any],
    horizon: int,
    signal_cache: dict[str, pd.Series] | None = None,
) -> dict[str, Any]:
    values: list[np.ndarray] = []
    times: list[pd.DatetimeIndex] = []
    by_symbol: dict[str, Any] = {}
    for symbol, frame in frame_map.items():
        signal = (
            signal_cache[symbol]
            if signal_cache is not None
            else spec["signal"](frame).fillna(False).astype(bool)
        )
        positions = _non_overlapping(signal, horizon)
        trade_values = _trade_values(frame, positions, horizon, spec["side"], ROUND_TRIP_COST_BPS)
        positions = positions[: len(trade_values)]
        symbol_times = frame.index[positions] if len(trade_values) else pd.DatetimeIndex([])
        values.append(trade_values)
        times.append(symbol_times)
        by_symbol[symbol] = {
            "signals": int(signal.sum()),
            "trades": int(len(trade_values)),
            "summary": _summary(trade_values),
        }
    pooled_values = np.concatenate(values) if values else np.empty(0, dtype=float)
    pooled_times = times[0].append(times[1:]) if times else pd.DatetimeIndex([])
    if len(pooled_times):
        order = np.argsort(pooled_times.to_numpy())
        pooled_values = pooled_values[order]
        pooled_times = pooled_times[order]
    return {"values": pooled_values, "times": pooled_times, "by_symbol": by_symbol}


def _window_summary(values: np.ndarray, times: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
    if len(values) == 0:
        return _summary(values)
    mask = (times >= start) & (times < end)
    return _summary(values[mask])


def _search_report(
    *,
    scope_days: int,
    data_dir: str | Path,
    futures_dir: str | Path,
    top_n: int,
) -> dict[str, Any]:
    specs = _families()
    latest: list[pd.Timestamp] = []
    for symbol in SYMBOLS:
        path = Path(data_dir) / f"{symbol}USDT_5m.parquet"
        timestamps = pd.read_parquet(path, columns=["timestamp"])["timestamp"]
        latest.append(pd.to_datetime(timestamps, utc=True, errors="coerce").max())
    scope_end = min(latest)
    raw = {symbol: _read_symbol(symbol, data_dir, scope_end, scope_days, futures_dir) for symbol in SYMBOLS}
    frames = {symbol: _build_frame(frame) for symbol, frame in raw.items()}
    _attach_cross_asset(frames)
    scope_start = scope_end - pd.Timedelta(days=scope_days)
    holdout_start = scope_end - pd.Timedelta(days=max(1, round(scope_days * 0.30)))
    recent_start = scope_end - pd.Timedelta(days=min(120, scope_days))
    # Signal expressions are horizon-independent.  Evaluating them once per
    # spec avoids repeating several large pandas boolean operations three times
    # for 48/96/192-bar exits.
    signal_cache = [
        {symbol: spec["signal"](frame).fillna(False).astype(bool) for symbol, frame in frames.items()}
        for spec in specs
    ]
    rows: list[dict[str, Any]] = []
    for spec_index, spec in enumerate(specs):
        for horizon in HORIZONS:
            pooled = _pooled(frames, spec, horizon, signal_cache[spec_index])
            values, times = pooled["values"], pooled["times"]
            rows.append(
                {
                    "family": spec["family"],
                    "side": spec["side"],
                    "params": spec["params"],
                    "horizon_bars": horizon,
                    "full": _summary(values),
                    "train": _window_summary(values, times, scope_start, holdout_start),
                    "holdout": _window_summary(values, times, holdout_start, scope_end + pd.Timedelta(minutes=1)),
                    "recent_120d": _window_summary(values, times, recent_start, scope_end + pd.Timedelta(minutes=1)),
                    "by_symbol": pooled["by_symbol"],
                    "signal_count": int(sum(item["signals"] for item in pooled["by_symbol"].values())),
                }
            )
    # Train-first discovery only.  Controls are calculated for a compact
    # shortlist after the grid is frozen; holdout is never used for ranking.
    rows.sort(key=lambda row: (row["train"].get("net_return_bps") if row["train"].get("net_return_bps") is not None else -math.inf, row["train"].get("pf") or -math.inf), reverse=True)
    shortlist = rows[: max(20, int(top_n))]
    for row in shortlist:
        spec = next(item for item in specs if item["side"] == row["side"] and item["params"] == row["params"])
        row["controls"] = []
        for symbol, frame in frames.items():
            signal = spec["signal"](frame).fillna(False).astype(bool)
            positions = _non_overlapping(signal, int(row["horizon_bars"]))
            row["controls"].append(
                {
                    "symbol": symbol,
                    **_controls(
                        frame,
                        signal,
                        positions,
                        int(row["horizon_bars"]),
                        row["side"],
                        holdout_start,
                        scope_end,
                    ),
                }
            )
    return {
        "schema_version": "positioning_breakout_strategy_v1",
        "report": "POSITIONING_CONDITIONED_BREAKOUT_CONTINUATION",
        "strategy_role": "INDEPENDENT_ALTERNATIVE",
        "core_link": None,
        "entry_exit_owned": True,
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "symbols": list(SYMBOLS),
        "timeframe": "5m",
        "scope": {
            "scope_days": scope_days,
            "scope_start": scope_start.isoformat(),
            "scope_end": scope_end.isoformat(),
            "holdout_start": holdout_start.isoformat(),
        },
        "blueprint": {
            "market_mechanism": "accepted range breakout with fresh OI participation and uncrowded positioning",
            "setup": "closed 5m bar breaks the causal prior 48/288-bar high or low with range and volume expansion",
            "trigger": "breakout close, close-location/body confirmation, OI increase and taker-side confirmation",
            "confirmation": "rolling 288-bar positioning percentile remains neutral rather than crowded",
            "invalidation": "no entry after the closed trigger; position is bounded by the explicit maturity horizon",
            "entry": "signal candle N close -> N+1 5m open",
            "exit": "fixed maturity at N+horizon; no core exit, stop or profit overlay is reused",
            "risk": "one non-overlapping position per symbol/family; round-trip cost 20 bps; no leverage in alpha discovery",
            "validation_gates": ["holdout", "stress_cost", "shifted", "random", "walk_forward", "monte_carlo", "max_drawdown"],
        },
        "execution_contract": {
            "signal": "closed bar N",
            "entry": "next 5m open N+1",
            "exit": "entry + horizon - 1 closed bars",
            "round_trip_cost_bps": ROUND_TRIP_COST_BPS,
            "stress_extra_cost_bps": STRESS_EXTRA_COST_BPS,
            "horizons": list(HORIZONS),
            "overlap": "non-overlapping per symbol and candidate",
        },
        "selection_policy": "train-first discovery; no full-sample quantile fit; shortlist controls only; no candidate/shadow mutation",
        "candidate_count": len(rows),
        "ranked": shortlist,
        "all_candidates": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--futures-dir", default="data/futures_context")
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--save", default="analysis/reports/positioning_breakout_strategy_730d_20260830.json")
    args = parser.parse_args()
    report = _search_report(
        scope_days=max(180, int(args.scope_days)),
        data_dir=args.data_dir,
        futures_dir=args.futures_dir,
        top_n=max(20, int(args.top_n)),
    )
    target = Path(args.save)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"saved": str(target), "candidate_count": report["candidate_count"], "shortlist": len(report["ranked"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
