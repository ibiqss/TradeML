# -*- coding: utf-8 -*-
"""Discovery screen for genuinely short-horizon SHORT mechanisms on 5m data.

This lab is intentionally separate from the frozen 1h downside-impulse core.
It uses Binance 5m OHLCV plus the historical 5m futures metrics (OI and
long/short/taker ratios), only at closed candles.  Results are exploratory and
must be passed through the canonical execution contract before shadow use.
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
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (12, 24, 48, 96, 288)  # 1h, 2h, 4h, 8h, 24h
COST_BPS = 20.0
TARGET_BPS = 70_000.0


def _load(symbol: str) -> pd.DataFrame:
    hist = pd.read_parquet(Path("data/historical") / f"{symbol}USDT_5m.parquet")
    hist["timestamp"] = pd.to_datetime(hist["timestamp"], unit="ms", utc=True)
    hist = hist.set_index("timestamp").sort_index()
    metrics = pd.read_parquet(Path("data/futures_context") / f"{symbol}USDT_metrics_5m.parquet")
    metrics["create_time"] = pd.to_datetime(metrics["create_time"], unit="ms", utc=True)
    metrics = metrics.set_index("create_time").sort_index()
    keep = [c for c in ("sum_open_interest", "sum_open_interest_value", "sum_taker_long_short_vol_ratio", "count_long_short_ratio", "sum_long_short_ratio", "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio") if c in metrics]
    f = hist.join(metrics[keep], how="left")
    # Ratios are explicitly lagged one bar before being used as a decision
    # feature: the signal candle is fully closed at index N.
    f["oi_ret12"] = f["sum_open_interest"].pct_change(12)
    f["oi_ret48"] = f["sum_open_interest"].pct_change(48)
    f["taker_ratio"] = pd.to_numeric(f.get("sum_taker_long_short_vol_ratio"), errors="coerce")
    f["crowd_ratio"] = pd.to_numeric(f.get("count_long_short_ratio"), errors="coerce")
    f["top_ratio"] = pd.to_numeric(f.get("count_toptrader_long_short_ratio"), errors="coerce")
    f["ret3"] = f["close"].pct_change(3)
    f["ret12"] = f["close"].pct_change(12)
    f["ret48"] = f["close"].pct_change(48)
    f["atr48"] = (f["high"] - f["low"]).rolling(48, min_periods=24).mean()
    f["range"] = f["high"] - f["low"]
    f["range_mean48"] = f["range"].rolling(48, min_periods=24).mean()
    f["range_ratio"] = f["range"] / f["range_mean48"].replace(0.0, np.nan)
    f["close_loc"] = (f["close"] - f["low"]) / f["range"].replace(0.0, np.nan)
    f["upper_wick"] = (f["high"] - f[["open", "close"]].max(axis=1)) / f["close"].replace(0.0, np.nan)
    f["lower_wick"] = (f[["open", "close"]].min(axis=1) - f["low"]) / f["close"].replace(0.0, np.nan)
    f["rvol48"] = f["quote_volume"] / f["quote_volume"].rolling(48, min_periods=24).mean()
    f["trades_rvol48"] = f["num_trades"] / f["num_trades"].rolling(48, min_periods=24).mean()
    f["high288"] = f["high"].rolling(288, min_periods=144).max().shift(1)
    f["low288"] = f["low"].rolling(288, min_periods=144).min().shift(1)
    f["high864"] = f["high"].rolling(864, min_periods=432).max().shift(1)
    f["low864"] = f["low"].rolling(864, min_periods=432).min().shift(1)
    f["ema48"] = f["close"].ewm(span=48, adjust=False, min_periods=48).mean()
    f["ema288"] = f["close"].ewm(span=288, adjust=False, min_periods=288).mean()
    f.attrs["symbol"] = symbol
    return f


def _families() -> dict[str, Any]:
    return {
        "crowded_long_failed_breakout": lambda f: (f["high"] > f["high288"]) & (f["close"] < f["high288"]) & (f["close_loc"] <= 0.45) & (f["taker_ratio"] >= 1.05) & (f["crowd_ratio"] >= 1.05),
        "crowded_long_oi_rollover": lambda f: (f["taker_ratio"] >= 1.05) & (f["crowd_ratio"] >= 1.05) & (f["oi_ret12"] <= -0.005) & (f["ret3"] <= 0.0) & (f["close"] < f["ema48"]),
        "taker_exhaustion_upper_sweep": lambda f: (f["high"] > f["high288"]) & (f["upper_wick"] >= f["range"] / f["close"] * 0.30) & (f["taker_ratio"] >= 1.10) & (f["close_loc"] <= 0.40),
        "oi_build_downside_acceptance": lambda f: (f["close"] < f["low288"]) & (f["close_loc"] <= 0.40) & (f["oi_ret12"] >= 0.005) & (f["taker_ratio"] <= 0.95),
        "oi_unwind_downside_flush": lambda f: (f["close"] < f["low288"]) & (f["close_loc"] <= 0.40) & (f["oi_ret12"] <= -0.005) & (f["taker_ratio"] <= 0.95),
        "high_volume_rejection": lambda f: (f["high"] > f["high864"]) & (f["close"] < f["high864"]) & (f["close_loc"] <= 0.35) & (f["rvol48"] >= 1.5) & (f["taker_ratio"] <= 0.95),
        "compression_breakdown_acceptance": lambda f: (f["close"] < f["low288"]) & (f["range_ratio"] >= 1.25) & (f["rvol48"] >= 1.2) & (f["ret48"] <= -0.005),
        "trend_retest_ema_rejection": lambda f: (f["ema48"] < f["ema288"]) & (f["high"] >= f["ema48"]) & (f["close"] < f["ema48"]) & (f["taker_ratio"] <= 0.98) & (f["close_loc"] <= 0.50),
        "large_participation_weak_close": lambda f: (f["rvol48"] >= 2.0) & (f["trades_rvol48"] >= 1.5) & (f["close_loc"] <= 0.30) & (f["ret3"] <= -0.002) & (f["taker_ratio"] <= 0.95),
    }


def _events(f: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[int]:
    s = signal.reindex(f.index).fillna(False).astype(bool)
    s &= f.index >= start; s &= f.index <= end
    return [int(f.index.get_loc(ts)) for ts in non_overlapping_event_index(f, s, int(horizon))]


def _returns(f: pd.DataFrame, events: list[int], horizon: int) -> np.ndarray:
    values: list[float] = []
    for i in events:
        if i + horizon >= len(f):
            continue
        entry = float(f["open"].iloc[i + 1]); close = float(f["close"].iloc[i + horizon])
        if np.isfinite(entry) and entry > 0 and np.isfinite(close):
            values.append((entry - close) / entry * 10000.0 - COST_BPS)
    return np.asarray(values, dtype=float)


def _stats(values: np.ndarray) -> dict[str, Any]:
    if not len(values):
        return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None, "avg_bps": None}
    win = float(values[values > 0].sum()); loss = float(-values[values < 0].sum())
    return {"trades": int(len(values)), "net_bps": float(values.sum()), "pf": float(win / loss) if loss else None, "win_rate": float((values > 0).mean()), "avg_bps": float(values.mean())}


def run(*, scope_days: int = 730, top_n: int = 50) -> dict[str, Any]:
    frames = {s: _load(s) for s in SYMBOLS}
    end = min(f.index.max() for f in frames.values()); start = end - pd.Timedelta(days=int(scope_days)); split = start + (end - start) * 0.70
    families = _families(); rows: list[dict[str, Any]] = []
    for family, fn in families.items():
        for horizon in HORIZONS:
            train: list[float] = []; hold: list[float] = []; full: list[float] = []; counts: dict[str, int] = {}
            for symbol, f in frames.items():
                events = _events(f, fn(f), horizon, start, end); counts[symbol] = len(events)
                train_e = [i for i in events if f.index[i] < split]; hold_e = [i for i in events if f.index[i] >= split]
                full.extend(_returns(f, events, horizon)); train.extend(_returns(f, train_e, horizon)); hold.extend(_returns(f, hold_e, horizon))
            train_s = _stats(np.asarray(train)); hold_s = _stats(np.asarray(hold)); full_s = _stats(np.asarray(full))
            rows.append({"family": family, "horizon_bars": horizon, "description": family.replace("_", " "), "counts": counts, "train": train_s, "holdout": hold_s, "full": full_s, "selection_score": float(train_s["net_bps"] or -1e18) if int(train_s["trades"] or 0) >= 20 else -1e18})
    rows.sort(key=lambda x: float(x["selection_score"]), reverse=True)
    return {"schema_version": "short_70k_5m_context_research_v1", "report": "SHORT_70K_5M_CONTEXT_RESEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "5m", "scope_days": scope_days, "scope_start": start.isoformat(), "scope_end": end.isoformat(), "train_end": split.isoformat()}, "target": {"net_return_bps": TARGET_BPS, "meaning": "research target, not acceptance gate"}, "data_sources": {"ohlcv": "data/historical/*_5m.parquet", "futures_metrics": "data/futures_context/*_metrics_5m.parquet", "oi_context": "sum_open_interest"}, "search_policy": {"families": list(families), "horizons": list(HORIZONS), "selection": "train-only net bps, minimum 20 train events, next-open entry", "cost_bps": COST_BPS}, "coarse_count": len(rows), "rows": rows[: max(1, int(top_n))], "all_rows": rows, "report_hash": canonical_hash({"rows": rows, "scope": [start.isoformat(), end.isoformat()]})}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--scope-days", type=int, default=730); p.add_argument("--top-n", type=int, default=50); p.add_argument("--save", default="analysis/reports/short_70k_5m_context_research_20260831.json"); a = p.parse_args()
    r = run(scope_days=max(60, int(a.scope_days)), top_n=max(1, int(a.top_n))); path = Path(a.save); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(r, ensure_ascii=False, indent=2, default=str), encoding="utf-8"); print(f"Saved: {path} | rows={len(r['all_rows'])}")
    for row in r["rows"]:
        print(row["family"], row["horizon_bars"], row["full"].get("trades"), round(float(row["full"].get("net_bps") or 0.0), 1), "train", round(float(row["train"].get("net_bps") or 0.0), 1), "hold", round(float(row["holdout"].get("net_bps") or 0.0), 1))


if __name__ == "__main__": main()
