# -*- coding: utf-8 -*-
"""Research-only context matrix for the frozen 69k LONG reference.

This module deliberately sits *beside* the frozen core.  It does not mutate a
blueprint, candidate registry, shadow bundle, or live configuration.  The
matrix answers four separate questions on the same accepted signal universe:

* fixed holding horizons (48..144 hourly bars);
* causal 1h market-context partitions (regime, breadth, premium/basis, OI,
  flow and order-book context);
* pre-declared context filters, with skipped winner/loser accounting; and
* a paired 1h-signal -> 5m-execution timing probe.

All features are read at or before the signal candle.  Context partitions are
descriptive unless they are positive in both the tune and untouched lockbox;
the report never promotes a result.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import (  # noqa: E402
    _build_events,
    _summary as source_summary,
)
from analysis.strategy_factory.long_50k_rolling_loss_window_search import (  # noqa: E402
    EXTENSION_MIX,
    WindowSpec,
    apply_window,
)
from analysis.strategy_factory.long_50k_trade_autopsy import _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402


VERSION = "long_50k_context_research_matrix_v1"
REFERENCE_REPORT = "analysis/reports/long_50k_overfit_audit_730d_20260829.json"
COMBO_REPORT = ROOT / "analysis/reports/long_50k_loss_gate_combo_search_730d_20260828.json"
DEFAULT_SAVE = ROOT / "analysis/reports/long_50k_context_research_matrix_730d_20260829.json"
DEFAULT_CSV = ROOT / "analysis/reports/long_50k_context_research_matrix_trades_730d_20260829.csv"
OVERLAY = WindowSpec("global_loss2_window48h_pause48h", "global", 2, 48, 48)
HORIZONS = (48, 60, 72, 84, 96, 120, 144)
ROUND_TRIP_COST_BPS = 20.0
STRESS_EXTRA_BPS = 30.0
# The frozen 69k reference is a fixed-horizon alpha reference with no
# protective stop. A hard stop is a separate risk experiment and must not be
# silently mixed into horizon/context attribution.
HARD_STOP_BPS: float | None = None
TIMEFRAME = "1h"


def _utc(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _summary(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    items = list(rows)
    values = np.asarray([float(row.get("net_return_bps", 0.0)) for row in items], dtype=float)
    values = values[np.isfinite(values)]
    winners = values[values > 0.0]
    losers = values[values < 0.0]
    equity = np.cumsum(values)
    peak = np.maximum.accumulate(np.r_[0.0, equity])
    dd = float(np.max(peak[1:] - equity)) if len(values) else 0.0
    return {
        "trade_count": int(len(values)),
        "positive_trades": int(len(winners)),
        "negative_trades": int(len(losers)),
        "win_rate_pct": float(100.0 * len(winners) / len(values)) if len(values) else None,
        "net_return_bps": float(values.sum()) if len(values) else 0.0,
        "winner_bps": float(winners.sum()) if len(winners) else 0.0,
        "loser_bps": float(losers.sum()) if len(losers) else 0.0,
        "loss_bps_abs": float(-losers.sum()) if len(losers) else 0.0,
        "profit_factor": float(winners.sum() / abs(losers.sum())) if len(losers) and losers.sum() else None,
        "max_drawdown_bps": dd,
        "average_trade_bps": float(values.mean()) if len(values) else None,
        "median_trade_bps": float(np.median(values)) if len(values) else None,
        "worst_trade_bps": float(values.min()) if len(values) else None,
    }


def _key(row: dict[str, Any]) -> tuple[str, int]:
    return str(row["symbol"]), int(row["signal_index"])


def _period_bounds(rows: list[dict[str, Any]]) -> dict[str, pd.Timestamp]:
    ordered = sorted(rows, key=lambda row: _utc(row["signal_time"]))
    times = [_utc(row["signal_time"]) for row in ordered]
    return {
        "tune_start": times[max(1, int(len(times) * 0.60))],
        "lockbox_start": times[max(2, int(len(times) * 0.80))],
        "recent_start": max(times) - pd.Timedelta(days=120),
    }


def _slice(rows: list[dict[str, Any]], start: pd.Timestamp | None, end: pd.Timestamp | None) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if (start is None or _utc(row["signal_time"]) >= start)
        and (end is None or _utc(row["signal_time"]) < end)
    ]


def _windows(rows: list[dict[str, Any]], bounds: dict[str, pd.Timestamp]) -> dict[str, Any]:
    return {
        "full": _summary(rows),
        "train": _summary(_slice(rows, None, bounds["tune_start"])),
        "tune": _summary(_slice(rows, bounds["tune_start"], bounds["lockbox_start"])),
        "lockbox": _summary(_slice(rows, bounds["lockbox_start"], None)),
        "recent_120d": _summary(_slice(rows, bounds["recent_start"], None)),
    }


def _numpy(frame: pd.DataFrame, name: str) -> np.ndarray:
    if name not in frame:
        return np.full(len(frame), np.nan, dtype=float)
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)


def _contiguous(index: pd.DatetimeIndex, start: int, end: int, step: str = "1h") -> bool:
    if start < 0 or end >= len(index) or end < start:
        return False
    if end == start:
        return True
    return bool((index[start : end + 1][1:] - index[start : end + 1][:-1] == pd.Timedelta(step)).all())


def _fixed_horizon(row: dict[str, Any], frame: pd.DataFrame, horizon: int, stress_extra_bps: float = 0.0) -> dict[str, Any] | None:
    entry_index = int(row["entry_index"])
    deadline = entry_index + int(horizon) - 1
    if not _contiguous(frame.index, entry_index, deadline):
        return None
    opens, highs, lows, closes = (_numpy(frame, name) for name in ("open", "high", "low", "close"))
    entry = float(opens[entry_index])
    if not math.isfinite(entry) or entry <= 0.0:
        return None
    exit_index = deadline
    exit_price = float(closes[deadline])
    reason = "MAX_TIME"
    if not math.isfinite(exit_price):
        return None
    gross = (exit_price / entry - 1.0) * 10000.0
    return {
        "symbol": str(row["symbol"]),
        "signal_index": int(row["signal_index"]),
        "signal_time": str(row["signal_time"]),
        "entry_index": entry_index,
        "entry_time": pd.Timestamp(frame.index[entry_index]).isoformat(),
        "exit_index": int(exit_index),
        "exit_time": pd.Timestamp(frame.index[exit_index]).isoformat(),
        "scheduled_horizon_bars": int(horizon),
        "bars_held": int(exit_index - entry_index + 1),
        "entry_price": entry,
        "exit_price": float(exit_price),
        "gross_return_bps": float(gross),
        "net_return_bps": float(gross - ROUND_TRIP_COST_BPS - stress_extra_bps),
        "fees_slippage_bps": ROUND_TRIP_COST_BPS,
        "stress_bps": float(stress_extra_bps),
        "exit_reason": reason,
        "source_key": f"{row['symbol']}:{int(row['signal_index'])}",
    }


def _fixed_horizon_screen(raw: list[dict[str, Any]], frames: dict[str, pd.DataFrame], core: list[dict[str, Any]], core_stress: list[dict[str, Any]], bounds: dict[str, pd.Timestamp]) -> dict[str, Any]:
    core_summary = _windows(core, bounds)
    results: list[dict[str, Any]] = []
    for horizon in HORIZONS:
        base = [trade for row in raw if (trade := _fixed_horizon(row, frames[str(row["symbol"])], horizon)) is not None]
        stress = [trade for row in raw if (trade := _fixed_horizon(row, frames[str(row["symbol"])], horizon, STRESS_EXTRA_BPS)) is not None]
        accepted, scheduler = apply_window(base, OVERLAY)
        accepted_stress, scheduler_stress = apply_window(stress, OVERLAY)
        accepted.sort(key=lambda item: _utc(item["signal_time"]))
        accepted_stress.sort(key=lambda item: _utc(item["signal_time"]))
        stats = _windows(accepted, bounds)
        stats["stress"] = _summary(accepted_stress)
        results.append({
            "horizon_bars": int(horizon),
            "summary": stats,
            "delta_vs_frozen_core": {
                "full_net_bps": float(stats["full"]["net_return_bps"] - core_summary["full"]["net_return_bps"]),
                "tune_net_bps": float(stats["tune"]["net_return_bps"] - core_summary["tune"]["net_return_bps"]),
                "lockbox_net_bps": float(stats["lockbox"]["net_return_bps"] - core_summary["lockbox"]["net_return_bps"]),
                "recent_120d_net_bps": float(stats["recent_120d"]["net_return_bps"] - core_summary["recent_120d"]["net_return_bps"]),
                "stress_net_bps": float(stats["stress"]["net_return_bps"] - _summary(core_stress)["net_return_bps"]),
            },
            "scheduler": {"accepted": len(accepted), "skipped": int(scheduler["skipped_trades"]), "stress_accepted": len(accepted_stress), "stress_skipped": int(scheduler_stress["skipped_trades"])},
            "per_symbol": {symbol: _summary([item for item in accepted if item["symbol"] == symbol]) for symbol in SYMBOLS},
        })
    return {"frozen_core": core_summary, "frozen_core_stress": _summary(core_stress), "horizons": results}


def _load_external(symbol: str, folder: str, filename: str) -> pd.DataFrame:
    path = ROOT / folder / filename
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_parquet(path).copy()
    if "timestamp" in frame.columns:
        idx = pd.to_datetime(frame.pop("timestamp"), utc=True)
    else:
        idx = pd.to_datetime(frame.index, utc=True)
    frame.index = idx
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def _asof_value(frame: pd.DataFrame, timestamp: pd.Timestamp, column: str) -> float:
    if frame.empty or column not in frame:
        return float("nan")
    pos = frame.index.searchsorted(timestamp, side="right") - 1
    if pos < 0:
        return float("nan")
    value = pd.to_numeric(pd.Series([frame.iloc[int(pos)][column]]), errors="coerce").iloc[0]
    return float(value) if pd.notna(value) else float("nan")


CONTEXT_COLUMNS = (
    "atr_rank_240", "efficiency_96", "rvol20", "compression_ratio96", "relative_strength_24",
    "peer_basket_return_24", "funding_z_48", "oi_pct_24", "flow_z48", "range_position48",
    "shock_ratio", "premium_index_close", "basis_bps", "book_imbalance_1_0_last",
    "book_imbalance_5_0_last", "book_bid_replenishment_1_0", "book_bid_depletion_1_0",
    "book_ask_withdrawal_1_0", "breadth_positive_pct_ex_target", "peer_mean_return24_bps",
)


def _context_rows(core: list[dict[str, Any]], frames: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    premium = {s: _load_external(s, "data/futures_context", f"{s}USDT_premium_index_1h.parquet") for s in SYMBOLS}
    mark = {s: _load_external(s, "data/futures_context", f"{s}USDT_mark_price_1h.parquet") for s in SYMBOLS}
    index = {s: _load_external(s, "data/futures_context", f"{s}USDT_index_price_1h.parquet") for s in SYMBOLS}
    books = {s: _load_external(s, "data/orderbook_context", f"{s}USDT_bookdepth_1h.parquet") for s in SYMBOLS}
    result: list[dict[str, Any]] = []
    for row in core:
        symbol = str(row["symbol"])
        frame = frames[symbol]
        signal_index = int(row["signal_index"])
        if signal_index < 0 or signal_index >= len(frame):
            continue
        timestamp = _utc(frame.index[signal_index])
        values: dict[str, Any] = {"symbol": symbol, "signal_index": signal_index, "signal_time": str(row["signal_time"]), "net_return_bps": float(row.get("net_return_bps", 0.0))}
        for name in CONTEXT_COLUMNS[:11]:
            values[name] = _asof_value(frame, timestamp, name)
        values["premium_index_close"] = _asof_value(premium[symbol], timestamp, "premium_index_close")
        mark_close = _asof_value(mark[symbol], timestamp, "close")
        index_close = _asof_value(index[symbol], timestamp, "close")
        values["basis_bps"] = (mark_close / index_close - 1.0) * 10000.0 if math.isfinite(mark_close) and math.isfinite(index_close) and index_close > 0 else float("nan")
        for name in CONTEXT_COLUMNS[13:18]:
            values[name] = _asof_value(books[symbol], timestamp, name)
        peer_returns: list[float] = []
        for peer in SYMBOLS:
            if peer == symbol:
                continue
            pf = frames[peer]
            pos = pf.index.searchsorted(timestamp, side="right") - 1
            if pos >= 24:
                closes = _numpy(pf, "close")
                start, end = float(closes[int(pos) - 24]), float(closes[int(pos)])
                if math.isfinite(start) and math.isfinite(end) and start > 0:
                    peer_returns.append((end / start - 1.0) * 10000.0)
        values["peer_mean_return24_bps"] = float(np.mean(peer_returns)) if peer_returns else float("nan")
        values["breadth_positive_pct_ex_target"] = float(np.mean(np.asarray(peer_returns) > 0.0)) if peer_returns else float("nan")
        result.append(values)
    return result


def _edges(values: np.ndarray) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if len(finite) < 20:
        return np.asarray([])
    return np.unique(np.nanquantile(finite, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]))


def _bucket_screen(rows: list[dict[str, Any]], bounds: dict[str, pd.Timestamp]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    train = _slice(rows, None, bounds["tune_start"])
    for feature in CONTEXT_COLUMNS:
        train_values = np.asarray([float(row.get(feature, np.nan)) for row in train], dtype=float)
        edges = _edges(train_values)
        if len(edges) < 3:
            output[feature] = {"status": "INSUFFICIENT_OR_NO_SEPARATION", "train_count": int(np.isfinite(train_values).sum())}
            continue
        buckets: list[list[dict[str, Any]]] = [[] for _ in range(len(edges) - 1)]
        for row in rows:
            value = float(row.get(feature, np.nan))
            if not math.isfinite(value):
                continue
            bucket = min(max(int(np.searchsorted(edges, value, side="right") - 1), 0), len(buckets) - 1)
            buckets[bucket].append(row)
        output[feature] = {
            "status": "DESCRIPTIVE",
            "train_count": int(np.isfinite(train_values).sum()),
            "train_fitted_edges": edges.tolist(),
            "buckets": [{"quantile": f"Q{i + 1}", "windows": _windows(bucket, bounds)} for i, bucket in enumerate(buckets)],
        }
    return output


def _filter_comparison(core: list[dict[str, Any]], allowed: set[tuple[str, int]], name: str, description: str, bounds: dict[str, pd.Timestamp]) -> dict[str, Any]:
    candidate = [row for row in core if _key(row) in allowed]
    removed = [row for row in core if _key(row) not in allowed]
    winners = [float(row.get("net_return_bps", 0.0)) for row in removed if float(row.get("net_return_bps", 0.0)) > 0]
    losers = [float(row.get("net_return_bps", 0.0)) for row in removed if float(row.get("net_return_bps", 0.0)) < 0]
    return {
        "name": name,
        "description": description,
        "summary": _windows(candidate, bounds),
        "comparison_vs_core": {
            "core_count": len(core), "candidate_count": len(candidate), "removed_count": len(removed),
            "skipped_winner_cost_bps": float(sum(winners)), "skipped_winner_count": len(winners),
            "skipped_loser_benefit_bps": float(-sum(losers)), "skipped_loser_count": len(losers),
            "full_net_delta_bps": float(_summary(candidate)["net_return_bps"] - _summary(core)["net_return_bps"]),
            "lockbox_net_delta_bps": float(_windows(candidate, bounds)["lockbox"]["net_return_bps"] - _windows(core, bounds)["lockbox"]["net_return_bps"]),
        },
    }


def _context_filters(core: list[dict[str, Any]], context: list[dict[str, Any]], bounds: dict[str, pd.Timestamp]) -> list[dict[str, Any]]:
    by_key = {_key(row): row for row in context}
    train = [row for row in context if _utc(row["signal_time"]) < bounds["tune_start"]]
    def q(feature: str, p: float) -> float:
        values = np.asarray([float(row.get(feature, np.nan)) for row in train], dtype=float)
        values = values[np.isfinite(values)]
        return float(np.quantile(values, p)) if len(values) else float("nan")
    med_atr = q("atr_rank_240", 0.5)
    p80_premium = q("premium_index_close", 0.8)
    policies: list[tuple[str, str, Any]] = [
        ("market_support", "At least half of the two peer returns are positive.", lambda f: math.isfinite(float(f.get("breadth_positive_pct_ex_target", np.nan))) and float(f["breadth_positive_pct_ex_target"]) >= 0.5),
        ("relative_strength_positive", "Target relative strength versus its peer basket is non-negative.", lambda f: math.isfinite(float(f.get("relative_strength_24", np.nan))) and float(f["relative_strength_24"]) >= 0.0),
        ("volatility_expansion", "Signal volatility rank is at or above the train median and relative volume is positive.", lambda f: math.isfinite(float(f.get("atr_rank_240", np.nan))) and float(f["atr_rank_240"]) >= med_atr and math.isfinite(float(f.get("rvol20", np.nan))) and float(f["rvol20"]) >= 1.0),
        ("basis_not_overheated", "Premium is not above the train 80th percentile.", lambda f: math.isfinite(float(f.get("premium_index_close", np.nan))) and float(f["premium_index_close"]) <= p80_premium),
        ("book_bid_support", "1% book has non-negative imbalance and non-negative bid replenishment.", lambda f: math.isfinite(float(f.get("book_imbalance_1_0_last", np.nan))) and float(f["book_imbalance_1_0_last"]) >= 0.0 and math.isfinite(float(f.get("book_bid_replenishment_1_0", np.nan))) and float(f["book_bid_replenishment_1_0"]) >= 0.0),
        ("orthogonal_stack", "Breadth, relative strength, non-overheated premium and bid support all agree.", lambda f: all(pred(f) for pred in (lambda x: math.isfinite(float(x.get("breadth_positive_pct_ex_target", np.nan))) and float(x["breadth_positive_pct_ex_target"]) >= 0.5, lambda x: math.isfinite(float(x.get("relative_strength_24", np.nan))) and float(x["relative_strength_24"]) >= 0.0, lambda x: math.isfinite(float(x.get("premium_index_close", np.nan))) and float(x["premium_index_close"]) <= p80_premium, lambda x: math.isfinite(float(x.get("book_imbalance_1_0_last", np.nan))) and float(x["book_imbalance_1_0_last"]) >= 0.0))),
    ]
    return [_filter_comparison(core, {_key(row) for row in context if predicate(row)}, name, description, bounds) for name, description, predicate in policies]


def _load_5m(symbol: str) -> pd.DataFrame:
    path = ROOT / "data" / "historical" / f"{symbol}USDT_5m.parquet"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_parquet(path).copy()
    if "timestamp" in frame.columns:
        frame.index = pd.to_datetime(frame.pop("timestamp"), utc=True)
    else:
        frame.index = pd.to_datetime(frame.index, utc=True)
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def _five_min_trade(row: dict[str, Any], frame: pd.DataFrame, variant: str) -> dict[str, Any] | None:
    if frame.empty:
        return None
    signal_time = _utc(row["signal_time"])
    original_entry = _utc(row["entry_time"])
    eligible = frame.loc[(frame.index > signal_time) & (frame.index <= original_entry)]
    if eligible.empty:
        return None
    anchor_close = float(eligible.iloc[0]["close"])
    chosen: pd.Timestamp | None = None
    if variant == "first_5m_after_signal":
        chosen = eligible.index[0]
    elif variant == "pullback25_reclaim":
        pulled = False
        for i in range(len(eligible) - 1):
            bar = eligible.iloc[i]
            if not pulled and float(bar["low"]) <= anchor_close * (1.0 - 25.0 / 10000.0):
                pulled = True
            if pulled and float(bar["close"]) >= anchor_close and i + 1 < len(eligible):
                chosen = eligible.index[i + 1]
                break
    elif variant == "hour_close_reclaim":
        pulled = False
        # ``signal_close`` is not part of the frozen event DTO. The last
        # closed 5m bar at/before the hourly signal is the causal equivalent.
        signal_pos = frame.index.searchsorted(signal_time, side="right") - 1
        signal_close = float(frame.iloc[int(signal_pos)]["close"]) if signal_pos >= 0 else float("nan")
        if not math.isfinite(signal_close):
            return None
        for i in range(len(eligible) - 1):
            bar = eligible.iloc[i]
            if float(bar["close"]) < signal_close:
                pulled = True
            if pulled and float(bar["close"]) >= signal_close:
                chosen = eligible.index[i + 1]
                break
    if chosen is None:
        # Fallback is still causal: use the last 5m bar at/before the frozen
        # hourly entry, never a nearest bar that could lie in the future.
        fallback_pos = frame.index.searchsorted(original_entry, side="right") - 1
        chosen = frame.index[int(fallback_pos)] if fallback_pos >= 0 else None
    if chosen is None:
        return None
    entry_pos = int(frame.index.get_loc(chosen))
    horizon_hours = int(row.get("scheduled_horizon_bars", 48))
    deadline = entry_pos + horizon_hours * 12 - 1
    if not _contiguous(frame.index, entry_pos, deadline, "5min"):
        return None
    opens, highs, lows, closes = (_numpy(frame, name) for name in ("open", "high", "low", "close"))
    entry = float(opens[entry_pos])
    if not math.isfinite(entry) or entry <= 0.0:
        return None
    exit_pos, exit_price, reason = deadline, float(closes[deadline]), "MAX_TIME"
    gross = (exit_price / entry - 1.0) * 10000.0
    return {
        "symbol": str(row["symbol"]), "signal_index": int(row["signal_index"]), "signal_time": str(row["signal_time"]),
        "entry_time": pd.Timestamp(frame.index[entry_pos]).isoformat(), "exit_time": pd.Timestamp(frame.index[exit_pos]).isoformat(),
        "entry_price": entry, "exit_price": float(exit_price), "gross_return_bps": float(gross),
        "net_return_bps": float(gross - ROUND_TRIP_COST_BPS), "variant": variant, "entry_delay_minutes": float((frame.index[entry_pos] - signal_time).total_seconds() / 60.0),
        "exit_reason": reason, "source_key": f"{row['symbol']}:{int(row['signal_index'])}",
    }


def _five_min_screen(core: list[dict[str, Any]], frames_5m: dict[str, pd.DataFrame]) -> dict[str, Any]:
    baseline = _summary(core)
    rows: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    for variant in ("first_5m_after_signal", "pullback25_reclaim", "hour_close_reclaim"):
        candidate = [trade for row in core if (trade := _five_min_trade(row, frames_5m[str(row["symbol"])], variant)) is not None]
        by_key = {_key(row): row for row in core}
        candidate_by_key = {(str(row["symbol"]), int(row["signal_index"])): row for row in candidate}
        deltas = [float(candidate_by_key[key]["net_return_bps"] - by_key[key].get("net_return_bps", 0.0)) for key in candidate_by_key if key in by_key]
        row = {"variant": variant, "summary": _summary(candidate), "paired": {"common_trades": len(deltas), "mean_delta_bps": float(np.mean(deltas)) if deltas else None, "total_delta_bps": float(sum(deltas)) if deltas else 0.0, "positive_delta_count": int(sum(delta > 0 for delta in deltas)), "negative_delta_count": int(sum(delta < 0 for delta in deltas))}, "coverage": {"candidate_trades": len(candidate), "core_trades": len(core), "coverage_pct": float(100.0 * len(candidate) / len(core)) if core else 0.0}, "per_symbol": {symbol: _summary([item for item in candidate if item["symbol"] == symbol]) for symbol in SYMBOLS}}
        results.append(row)
        rows.extend(candidate)
    return {"frozen_core": baseline, "variants": results, "trade_rows": rows}


def run(save_path: Path = DEFAULT_SAVE, csv_path: Path = DEFAULT_CSV) -> dict[str, Any]:
    raw_base, raw_stress = _build_events(COMBO_REPORT, EXTENSION_MIX)
    core, core_diag = apply_window(raw_base, OVERLAY)
    core_stress, core_stress_diag = apply_window(raw_stress, OVERLAY)
    core.sort(key=lambda row: _utc(row["signal_time"]))
    core_stress.sort(key=lambda row: _utc(row["signal_time"]))
    bounds = _period_bounds(core)
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    context = _context_rows(core, frames)
    context_by_key = {_key(row): row for row in context}
    context_rows = [context_by_key[key] for key in (_key(row) for row in core) if key in context_by_key]
    frames_5m = {symbol: _load_5m(symbol) for symbol in SYMBOLS}
    horizon = _fixed_horizon_screen(raw_base, frames, core, core_stress, bounds)
    buckets = _bucket_screen(context_rows, bounds)
    filters = _context_filters(core, context_rows, bounds)
    five_min = _five_min_screen(core, frames_5m)
    output = {
        "schema_version": VERSION,
        "report": "LONG_50K_CONTEXT_RESEARCH_MATRIX",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "source": {"reference_report": REFERENCE_REPORT, "combo_report": str(COMBO_REPORT.relative_to(ROOT)).replace("\\", "/"), "extension_mix": EXTENSION_MIX, "overlay": OVERLAY.__dict__},
        "contract": {"timeframe": TIMEFRAME, "signal": "frozen accepted core signal", "context_cutoff": "signal candle or earlier", "hard_stop_bps": HARD_STOP_BPS, "round_trip_cost_bps": ROUND_TRIP_COST_BPS, "stress_extra_bps": STRESS_EXTRA_BPS, "horizon_entry": "unchanged N+5 open for 1h screen", "five_min_probe": "paired, signal-to-original-entry bridge; no promotion"},
        "coverage": {"raw_events": len(raw_base), "core_events": len(core), "core_stress_events": len(core_stress), "context_rows": len(context_rows), "context_coverage_pct": float(100.0 * len(context_rows) / len(core)) if core else 0.0, "five_min_rows": {symbol: len(frame) for symbol, frame in frames_5m.items()}, "period_bounds": {name: value.isoformat() for name, value in bounds.items()}},
        "frozen_core": {"summary": _windows(core, bounds), "stress": _summary(core_stress), "scheduler": core_diag, "stress_scheduler": core_stress_diag},
        "horizon_screen": horizon,
        "context_quantile_diagnostics": buckets,
        "context_filter_screen": filters,
        "five_min_execution_screen": {key: value for key, value in five_min.items() if key != "trade_rows"},
        "decision": {"status": "RESEARCH_MORE", "reason": "This matrix is diagnostic. No feature/filter is accepted unless its causal train/tune/lockbox and stress evidence is independently validated; the frozen 69k core remains untouched."},
    }
    output["report_hash"] = canonical_hash(output)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(output, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    trade_rows: list[dict[str, Any]] = []
    for row in context_rows:
        trade_rows.append({"section": "context", **row})
    for item in five_min.get("trade_rows", []):
        trade_rows.append({"section": "five_min", **item})
    if trade_rows:
        pd.DataFrame(trade_rows).to_csv(csv_path, index=False)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_SAVE))
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    args = parser.parse_args()
    report = run(Path(args.save), Path(args.csv))
    core = report["frozen_core"]["summary"]["full"]
    print(f"CORE n={core['trade_count']} net={core['net_return_bps']:.2f} PF={core['profit_factor']}")
    for item in report["horizon_screen"]["horizons"]:
        delta = item["delta_vs_frozen_core"]
        print(f"H{item['horizon_bars']} n={item['summary']['full']['trade_count']} net={item['summary']['full']['net_return_bps']:.2f} delta={delta['full_net_bps']:.2f} lock_delta={delta['lockbox_net_bps']:.2f} stress_delta={delta['stress_net_bps']:.2f}")
    for item in report["context_filter_screen"]:
        comp = item["comparison_vs_core"]
        print(f"FILTER {item['name']} n={comp['candidate_count']} delta={comp['full_net_delta_bps']:.2f} skipW={comp['skipped_winner_cost_bps']:.2f} skipL={comp['skipped_loser_benefit_bps']:.2f} lock={comp['lockbox_net_delta_bps']:.2f}")
    for item in report["five_min_execution_screen"]["variants"]:
        print(f"5M {item['variant']} n={item['coverage']['candidate_trades']} paired_delta={item['paired']['total_delta_bps']}")
    print(f"Saved: {args.save}")
    print(f"CSV: {args.csv}")


if __name__ == "__main__":
    main()
