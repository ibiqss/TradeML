# -*- coding: utf-8 -*-
"""Research-only 5m SHORT mechanism screen over the wider universe.

This bounded discovery pass uses the available 5m OHLCV and historical OI /
positioning archives for eleven symbols.  Signals are closed-candle causal and
enter at the following open; no strategy or shadow artifact is produced.  The
screen deliberately reports train/holdout and per-symbol results so a pooled
70k number cannot hide concentration.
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

from analysis.pipeline_contracts import canonical_hash  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL", "ADA", "AVAX", "BNB", "DOGE", "DOT", "LINK", "LTC", "XRP")
SCOPE_DAYS = 730
HORIZONS = (48, 96, 288, 576)  # 4h, 8h, 24h, 48h in 5m bars
COST_BPS = 20.0


def _load(symbol: str) -> pd.DataFrame:
    key = f"{symbol}USDT"
    hist = pd.read_parquet(
        Path("data/historical") / f"{key}_5m.parquet",
        columns=["timestamp", "open", "high", "low", "close", "volume", "quote_volume", "delta_ratio"],
    )
    hist["timestamp"] = pd.to_datetime(hist["timestamp"], unit="ms", utc=True)
    hist = hist.set_index("timestamp").sort_index()
    metrics = pd.read_parquet(
        Path("data/futures_context") / f"{key}_metrics_5m.parquet",
        columns=["create_time", "sum_open_interest", "count_long_short_ratio", "sum_taker_long_short_vol_ratio"],
    )
    metrics["create_time"] = pd.to_datetime(metrics["create_time"], unit="ms", utc=True)
    metrics = metrics.set_index("create_time").sort_index()
    frame = hist.join(metrics, how="left")
    frame["oi"] = pd.to_numeric(frame["sum_open_interest"], errors="coerce")
    frame["oi_ret12"] = frame["oi"].pct_change(12)
    frame["oi_ret48"] = frame["oi"].pct_change(48)
    frame["crowd"] = pd.to_numeric(frame["count_long_short_ratio"], errors="coerce")
    frame["taker"] = pd.to_numeric(frame["sum_taker_long_short_vol_ratio"], errors="coerce")
    frame["ret3"] = frame["close"].pct_change(3)
    frame["ret12"] = frame["close"].pct_change(12)
    frame["ret48"] = frame["close"].pct_change(48)
    frame["ema48"] = frame["close"].ewm(span=48, adjust=False, min_periods=48).mean()
    frame["ema288"] = frame["close"].ewm(span=288, adjust=False, min_periods=288).mean()
    frame["range"] = (frame["high"] - frame["low"]).replace(0.0, np.nan)
    frame["close_loc"] = ((frame["close"] - frame["low"]) / frame["range"]).clip(0.0, 1.0).fillna(0.5)
    frame["rvol48"] = frame["quote_volume"] / frame["quote_volume"].rolling(48, min_periods=24).mean()
    frame["range_ratio"] = frame["range"] / frame["range"].rolling(48, min_periods=24).mean().shift(1)
    frame["high288_prev"] = frame["high"].rolling(288, min_periods=144).max().shift(1)
    frame["low288_prev"] = frame["low"].rolling(288, min_periods=144).min().shift(1)
    frame["low48_prev"] = frame["low"].rolling(48, min_periods=24).min().shift(1)
    frame["high48_prev"] = frame["high"].rolling(48, min_periods=24).max().shift(1)
    return frame


def _state_entry(condition: pd.Series, cooldown: int) -> pd.Series:
    value = condition.fillna(False).astype(bool)
    return value & ~value.shift(1).rolling(int(cooldown), min_periods=1).max().fillna(False).astype(bool)


def _families(f: pd.DataFrame) -> dict[str, pd.Series]:
    down = (f["close"] < f["ema288"]) & (f["ret48"] < 0.0)
    negative = (f["delta_ratio"] <= -0.02) | (f["taker"] <= 0.98)
    return {
        "oi_build_downside_acceptance": _state_entry((f["close"] < f["low288_prev"]) & (f["oi_ret12"] >= 0.005) & (f["taker"] <= 0.98) & (f["close_loc"] <= 0.45), 288),
        "oi_unwind_downside_acceptance": _state_entry((f["close"] < f["low288_prev"]) & (f["oi_ret12"] <= -0.005) & (f["taker"] <= 0.98) & (f["close_loc"] <= 0.45), 288),
        "upper_sweep_oi_rollover": _state_entry((f["high"] > f["high288_prev"]) & (f["close"] < f["high288_prev"]) & (f["oi_ret12"] <= -0.002) & (f["taker"] <= 0.98) & (f["close_loc"] <= 0.40), 288),
        "lower_high_break": _state_entry(down & (f["high"].shift(1) < f["high"].shift(2)) & (f["high"].shift(2) < f["high"].shift(3)) & (f["close"] < f["low48_prev"]) & negative, 288),
        "ema_breakdown": _state_entry(down & (f["close"] < f["ema48"]) & (f["close"] < f["low48_prev"]) & negative, 288),
        "rvol_breakdown": _state_entry((f["range_ratio"] >= 1.35) & (f["rvol48"] >= 1.20) & (f["close"] < f["low48_prev"]) & (f["close_loc"] <= 0.40), 288),
        "crowded_long_rollover": _state_entry((f["crowd"] >= 1.05) & (f["taker"] <= 0.98) & (f["oi_ret12"] <= 0.0) & (f["close"] < f["low48_prev"]) & (f["close_loc"] <= 0.45), 288),
        "bear_flag_break": _state_entry((f["ret48"].shift(12) <= -0.01) & (f["close"].shift(1) / f["low"].rolling(48, min_periods=24).min().shift(2) - 1.0 >= 0.002) & (f["close"] < f["low48_prev"]) & negative, 288),
    }


def _stats(values: list[float]) -> dict[str, Any]:
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None, "win_rate": None}
    wins = float(a[a > 0].sum()); losses = float(-a[a < 0].sum())
    return {"trades": int(len(a)), "net_bps": float(a.sum()), "avg_bps": float(a.mean()), "pf": float(wins / losses) if losses else None, "win_rate": float((a > 0).mean())}


def _events(frame: pd.DataFrame, signal: pd.Series, start: pd.Timestamp, end: pd.Timestamp, horizon: int) -> list[int]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool) & (frame.index >= start) & (frame.index < end)
    indices = np.flatnonzero(mask.to_numpy())
    out: list[int] = []
    last = -10**12
    for idx in indices:
        idx = int(idx)
        if idx - last < int(horizon):
            continue
        if idx + int(horizon) < len(frame):
            out.append(idx); last = idx
    return out


def _values(frame: pd.DataFrame, indices: list[int], horizon: int) -> list[float]:
    out: list[float] = []
    opens = frame["open"].to_numpy(dtype=float); closes = frame["close"].to_numpy(dtype=float)
    for idx in indices:
        entry = opens[idx + 1]; exit_price = closes[idx + int(horizon)]
        if np.isfinite(entry) and entry > 0 and np.isfinite(exit_price):
            out.append((entry - exit_price) / entry * 10000.0 - COST_BPS)
    return out


def run(*, scope_days: int = SCOPE_DAYS, min_trades: int = 20) -> dict[str, Any]:
    end_candidates: list[pd.Timestamp] = []
    for symbol in SYMBOLS:
        key = f"{symbol}USDT"
        table = pd.read_parquet(Path("data/historical") / f"{key}_5m.parquet", columns=["timestamp"])
        end_candidates.append(pd.to_datetime(table["timestamp"], unit="ms", utc=True).max())
    end = min(end_candidates); start = end - pd.Timedelta(days=int(scope_days)); split = start + (end - start) * 0.70
    rows: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        frame = _load(symbol)
        family_masks = _families(frame)
        for family, mask in family_masks.items():
            for horizon in HORIZONS:
                train_idx = _events(frame, mask, start, split, horizon)
                hold_idx = _events(frame, mask, split, end, horizon)
                train = _stats(_values(frame, train_idx, horizon)); hold = _stats(_values(frame, hold_idx, horizon)); full = _stats(_values(frame, train_idx + hold_idx, horizon))
                rows.append({"symbol": symbol, "family": family, "horizon_5m": horizon, "train": train, "holdout": hold, "full": full, "selection_score": float(train["net_bps"]) if int(train["trades"]) >= int(min_trades) else -1e18})
    ranked = sorted(rows, key=lambda x: float(x["selection_score"]), reverse=True)
    return {"schema_version": "short_70k_5m_wide_screen_v1", "report": "SHORT_70K_5M_WIDE_SCREEN", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "5m", "scope_days": int(scope_days), "scope_start": start.isoformat(), "scope_end": end.isoformat(), "train_end": split.isoformat()}, "cost_bps": COST_BPS, "target_net_bps": 70000.0, "rows": rows, "top_results": ranked[:40], "report_hash": canonical_hash(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--min-trades", type=int, default=20); parser.add_argument("--save", default="analysis/reports/short_70k_5m_wide_screen_5m_730d_20260831.json"); args = parser.parse_args(); report = run(scope_days=max(60, int(args.scope_days)), min_trades=max(1, int(args.min_trades))); path = Path(args.save); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"); print(f"Saved: {path} | rows={len(report['rows'])}"); [print(x['symbol'], x['family'], x['horizon_5m'], x['full']['trades'], round(float(x['full']['net_bps']), 1), 'train', round(float(x['train']['net_bps']), 1), 'hold', round(float(x['holdout']['net_bps']), 1)) for x in report['top_results'][:40]]


if __name__ == "__main__":
    main()
