# -*- coding: utf-8 -*-
"""Fast, research-only native 5m SHORT reclaim/continuation screen.

The screen is intentionally separate from the 1h router.  It tests a small
set of causal 5m sequences with public OHLCV/OI/taker context and reports
both pooled bps and per-trade/per-symbol normalised results so extra trade
count cannot masquerade as stronger alpha.  It never creates candidates or
runtime configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.short_70k_5m_oi_sequence_search import _load


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (48, 96, 144)  # 4h, 8h, 12h on 5m bars
COOLDOWN = 48
COST_BPS = 20.0


def _prep(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["prior_high288"] = out["high"].rolling(288, min_periods=144).max().shift(1)
    out["prior_low288"] = out["low"].rolling(288, min_periods=144).min().shift(1)
    out["prior_low48"] = out["low"].rolling(48, min_periods=24).min().shift(1)
    out["prior_high48"] = out["high"].rolling(48, min_periods=24).max().shift(1)
    out["ema96"] = out["close"].ewm(span=96, adjust=False, min_periods=96).mean()
    out["range"] = out["high"] - out["low"]
    out["close_loc"] = (out["close"] - out["low"]) / out["range"].replace(0.0, np.nan)
    out["ret12"] = out["close"].pct_change(12)
    out["ret48"] = out["close"].pct_change(48)
    out["oi_up"] = out["oi_ret12"] >= 0.002
    out["oi_down"] = out["oi_ret12"] <= -0.002
    out["taker_sell"] = out["taker"] <= 0.98
    out["crowded_long"] = out["crowd"] >= 1.03
    out["top_long"] = out["top"] >= 1.03
    return out


def _state_entry(signal: pd.Series) -> pd.Series:
    value = signal.fillna(False).astype(bool)
    return value & ~value.shift(1).rolling(COOLDOWN, min_periods=1).max().fillna(False).astype(bool)


def _families(frame: pd.DataFrame) -> dict[str, pd.Series]:
    # Every expression is evaluated on the closed 5m candle; shifted rolling
    # levels exclude the current candle and the next-open fill is applied later.
    upper_fail = (frame["high"].shift(1) > frame["prior_high288"].shift(1)) & (frame["close"].shift(1) < frame["prior_high288"].shift(1))
    lower_break = frame["close"] < frame["low"].shift(1)
    return {
        "upper_fail_lower_break": _state_entry(upper_fail & lower_break & frame["oi_up"] & frame["taker_sell"] & (frame["close_loc"] <= 0.45)),
        "breakdown_retest_reject": _state_entry((frame["close"].shift(1) < frame["prior_low48"].shift(1)) & (frame["high"] >= frame["prior_low48"]) & (frame["close"] < frame["prior_low48"]) & frame["oi_up"] & frame["taker_sell"]),
        "crowded_long_rollover": _state_entry(frame["crowded_long"] & (frame["oi_ret12"] <= -0.002) & (frame["ret12"] <= 0.0) & (frame["close"] < frame["ema96"]) & frame["taker_sell"]),
        "top_trader_rollover": _state_entry(frame["top_long"] & (frame["top"] < frame["top"].shift(1)) & (frame["ret12"] <= 0.0) & (frame["close"] < frame["ema96"]) & frame["taker_sell"]),
        "oi_build_downside_acceptance": _state_entry((frame["close"] < frame["prior_low288"]) & frame["oi_up"] & frame["taker_sell"] & (frame["close_loc"] <= 0.40)),
        "oi_unwind_downside_acceptance": _state_entry((frame["close"] < frame["prior_low288"]) & frame["oi_down"] & frame["taker_sell"] & (frame["close_loc"] <= 0.40)),
    }


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[int]:
    value = signal.reindex(frame.index).fillna(False).astype(bool)
    value &= frame.index >= start
    value &= frame.index <= end
    positions = np.flatnonzero(value.to_numpy())
    kept: list[int] = []
    last = -(horizon + 1)
    for i in positions:
        if i + horizon >= len(frame):
            continue
        if int(i) - last >= max(horizon + 1, COOLDOWN):
            kept.append(int(i)); last = int(i)
    return kept


def _values(frame: pd.DataFrame, events: list[int], horizon: int) -> np.ndarray:
    if not events:
        return np.asarray([], dtype=float)
    entry = frame["open"].iloc[np.asarray(events) + 1].to_numpy(dtype=float)
    close = frame["close"].iloc[np.asarray(events) + horizon].to_numpy(dtype=float)
    valid = np.isfinite(entry) & (entry > 0.0) & np.isfinite(close)
    return ((entry[valid] - close[valid]) / entry[valid] * 10000.0) - COST_BPS


def _stats(values: np.ndarray) -> dict[str, float | int | None]:
    if not len(values):
        return {"trades": 0, "net_bps": None, "avg_bps": None, "pf": None, "win_rate": None}
    wins = float(values[values > 0].sum()); losses = float(-values[values < 0].sum())
    return {"trades": int(len(values)), "net_bps": float(values.sum()), "avg_bps": float(values.mean()), "pf": float(wins / losses) if losses else None, "win_rate": float((values > 0).mean())}


def run(scope_days: int = 730) -> dict[str, Any]:
    frames = {symbol: _prep(_load(symbol)) for symbol in SYMBOLS}
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = start + (end - start) * 0.70
    rows: list[dict[str, Any]] = []
    for family in _families(frames[SYMBOLS[0]]):
        for horizon in HORIZONS:
            by_symbol: dict[str, Any] = {}
            pooled: list[float] = []; train: list[float] = []; hold: list[float] = []
            for symbol, frame in frames.items():
                events = _events(frame, _families(frame)[family], horizon, start, end)
                train_events = [i for i in events if frame.index[i] < split]
                hold_events = [i for i in events if frame.index[i] >= split]
                vals = _values(frame, events, horizon); tr = _values(frame, train_events, horizon); ho = _values(frame, hold_events, horizon)
                pooled.extend(vals.tolist()); train.extend(tr.tolist()); hold.extend(ho.tolist())
                by_symbol[symbol] = {"full": _stats(vals), "train": _stats(tr), "holdout": _stats(ho)}
            full_stats = _stats(np.asarray(pooled)); train_stats = _stats(np.asarray(train)); hold_stats = _stats(np.asarray(hold))
            rows.append({"family": family, "horizon_bars": horizon, "full": full_stats, "train": train_stats, "holdout": hold_stats, "per_symbol": by_symbol, "selection_score": float(train_stats["net_bps"] or -1e18) if int(train_stats["trades"] or 0) >= 20 else -1e18})
    rows.sort(key=lambda row: float(row["selection_score"]), reverse=True)
    return {
        "schema_version": "short_70k_5m_reclaim_sequence_search_v1",
        "report": "SHORT_70K_5M_RECLAIM_SEQUENCE_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"signal_timeframe": "5m", "scope_days": int(scope_days), "scope_start": start.isoformat(), "scope_end": end.isoformat(), "train_end": split.isoformat()},
        "execution_contract": {"entry": "closed 5m signal N -> next 5m open", "exit": "fixed horizon", "cooldown_bars": COOLDOWN, "cost_bps": COST_BPS},
        "target": {"net_return_bps": 70000.0, "meaning": "research target, not acceptance gate"},
        "rows": rows,
        "report_hash": canonical_hash(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/short_70k_5m_reclaim_sequence_search_5m_730d_20260831.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)))
    path = Path(args.save); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {path} | rows={len(report['rows'])}")
    for row in report["rows"]:
        print(row["family"], row["horizon_bars"], row["full"]["trades"], round(float(row["full"]["net_bps"] or 0), 1), "avg", round(float(row["full"]["avg_bps"] or 0), 2), "train", round(float(row["train"]["net_bps"] or 0), 1), "hold", round(float(row["holdout"]["net_bps"] or 0), 1))


if __name__ == "__main__":
    main()
