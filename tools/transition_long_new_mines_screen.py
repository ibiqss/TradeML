# -*- coding: utf-8 -*-
"""Research-only TRANSITION LONG screen for independent cross-asset mines.

The existing transition breakout probes repeatedly transformed the same
price/flow acceptance idea.  This screen asks a different question: can
relative weakness failure, session-boundary reversal, or premium dislocation
produce a separate long mechanism inside TRANSITION?  It is a descriptive
shortlist first; canonical controls are run only on explicitly selected rows.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.new_mine_edge_search import build_frames, mines  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "TRANSITION"
HORIZONS = (4, 8, 12, 16, 24, 48, 96)
DELAYS = (0, 1, 2, 4)
SCOPE_DAYS = 940
BASE_COST_BPS = 20.0


def _stats(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None, "max_dd_bps": 0.0}
    wins, losses = values[values > 0.0], values[values < 0.0]
    equity = np.cumsum(values)
    return {
        "trades": int(len(values)),
        "net_bps": float(values.sum()),
        "avg_bps": float(values.mean()),
        "pf": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
        "max_dd_bps": float((np.maximum.accumulate(equity) - equity).max()),
        "win_rate": float((values > 0.0).mean()),
    }


def _attach_regimes(new_frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    canonical = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    out: dict[str, pd.DataFrame] = {}
    for symbol, frame in new_frames.items():
        value = frame.copy()
        value.index = pd.to_datetime(value.index, utc=True)
        table = canonical[symbol].attrs.get("_contract_regime_table")
        if not isinstance(table, pd.DataFrame):
            raise RuntimeError(f"missing regime table for {symbol}")
        table = table.copy()
        table.index = pd.to_datetime(table.index, utc=True)
        value.attrs["_contract_regime_table"] = table.reindex(value.index)
        value.attrs["symbol"] = symbol
        value.attrs["timeframe"] = "1h"
        out[symbol] = value
    return out


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int) -> list[int]:
    regime = frame.attrs["_contract_regime_table"]["regime_id"].reindex(frame.index).eq(REGIME).to_numpy()
    values = signal.reindex(frame.index).fillna(False).astype(bool).to_numpy() & regime
    raw = np.flatnonzero(values)
    chosen: list[int] = []
    last = -10**9
    for pos in raw:
        # The signal candle itself is N; entry is N+1 and the final close is
        # N+horizon.  Keep horizons non-overlapping per symbol.
        if int(pos) >= last + int(horizon) and int(pos) + int(horizon) < len(frame) - 1:
            chosen.append(int(pos))
            last = int(pos)
    return chosen


def _values(frame: pd.DataFrame, positions: list[int], horizon: int) -> tuple[np.ndarray, pd.DatetimeIndex]:
    if not positions:
        return np.asarray([], dtype=float), pd.DatetimeIndex([], tz="UTC")
    positions = np.asarray(positions, dtype=int)
    entry = frame["open"].to_numpy(dtype=float)[positions + 1]
    exit_close = frame["close"].to_numpy(dtype=float)[positions + horizon]
    values = (exit_close - entry) / entry * 10000.0 - BASE_COST_BPS
    return values, frame.index[positions]


def _mine_map() -> dict[str, Any]:
    return {mine.name: mine for mine in mines() if mine.side == "LONG"}


def run(scope_days: int = SCOPE_DAYS) -> dict[str, Any]:
    frames = _attach_regimes(build_frames())
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = start + (end - start) * 0.70
    holdout_start = end - (end - start) * 0.30
    mine_map = _mine_map()
    rows: list[dict[str, Any]] = []
    for mine_name, mine in sorted(mine_map.items()):
        for delay in DELAYS:
            for horizon in HORIZONS:
                pooled: list[tuple[pd.Timestamp, float]] = []
                per_symbol: dict[str, Any] = {}
                for symbol, frame in frames.items():
                    base = mine.fn(frame).fillna(False).astype(bool)
                    signal = base.shift(int(delay)).fillna(False).astype(bool)
                    positions = [p for p in _events(frame, signal, horizon) if start <= frame.index[p] <= end]
                    vals, times = _values(frame, positions, horizon)
                    pooled.extend((pd.Timestamp(t), float(v)) for t, v in zip(times, vals))
                    per_symbol[symbol] = {"full": _stats(vals), "train": _stats(vals[times < split] if len(vals) else vals), "holdout": _stats(vals[times >= holdout_start] if len(vals) else vals), "positions": len(positions)}
                pooled.sort(key=lambda item: item[0])
                vals = np.asarray([v for _, v in pooled], dtype=float)
                times = pd.DatetimeIndex([t for t, _ in pooled]) if pooled else pd.DatetimeIndex([], tz="UTC")
                rows.append({
                    "mine": mine_name,
                    "mechanism": mine.mechanism,
                    "delay_bars": int(delay),
                    "horizon_bars": int(horizon),
                    "full": _stats(vals),
                    "train": _stats(vals[times < split] if len(vals) else vals),
                    "holdout": _stats(vals[times >= holdout_start] if len(vals) else vals),
                    "recent_120d": _stats(vals[times >= end - pd.Timedelta(days=120)] if len(vals) else vals),
                    "stress": _stats(vals - 40.0),
                    "per_symbol": per_symbol,
                })
    # Ranking is exploratory only: train/holdout first, then lower drawdown.
    rows.sort(key=lambda row: (float(row["train"]["net_bps"]), float(row["holdout"]["net_bps"]), -float(row["full"]["max_dd_bps"])), reverse=True)
    return {
        "schema_version": "transition_long_new_mines_screen_v1",
        "report": "TRANSITION_LONG_NEW_MINES_SCREEN",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side": "LONG",
        "regime": REGIME,
        "symbols": list(SYMBOLS),
        "scope": {"scope_days": int(scope_days), "start": start.isoformat(), "train_end": split.isoformat(), "holdout_start": holdout_start.isoformat(), "end": end.isoformat()},
        "mines": {name: {"mechanism": mine.mechanism} for name, mine in mine_map.items()},
        "grid": {"delays": list(DELAYS), "horizons": list(HORIZONS), "base_cost_bps": BASE_COST_BPS, "episode_or_bar_policy": "transition-only, per-symbol non-overlap"},
        "results": rows,
        "data_snapshot_id": canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--save", default="analysis/reports/transition_long_new_mines_screen_940d_20260902.json")
    parser.add_argument("--top-n", type=int, default=30)
    args = parser.parse_args()
    report = run(int(args.scope_days))
    target = Path(args.save)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Saved: {target} rows={len(report['results'])}")
    for row in report["results"][: max(1, int(args.top_n))]:
        print(row["mine"], "delay", row["delay_bars"], "h", row["horizon_bars"], "full", row["full"], "holdout", row["holdout"], "recent", row["recent_120d"], flush=True)


if __name__ == "__main__":
    main()
