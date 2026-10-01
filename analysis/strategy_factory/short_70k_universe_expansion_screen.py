# -*- coding: utf-8 -*-
"""Exploratory SHORT screen on the wider OHLCV/OI universe.

The three-coin contract remains the comparable target.  This report answers a
separate question: do the same pre-registered downside stories generalise to
other liquid symbols when only their available 1h OHLCV and 5m futures
metrics are used?  Pooled bps is deliberately accompanied by equal-weight
per-symbol and per-trade statistics; adding symbols is not treated as alpha.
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


SYMBOLS = ("BTC", "ETH", "SOL", "ADA", "AVAX", "BNB", "DOGE", "DOT", "LINK", "LTC", "XRP")
HORIZON = 48
COOLDOWN = 48
COST_BPS = 20.0


def _load(symbol: str) -> pd.DataFrame:
    key = f"{symbol}USDT"
    hist = pd.read_parquet(Path("data/historical") / f"{key}_1h.parquet")
    hist["timestamp"] = pd.to_datetime(hist["timestamp"], utc=True)
    frame = hist.set_index("timestamp").sort_index()
    metrics = pd.read_parquet(Path("data/futures_context") / f"{key}_metrics_5m.parquet")
    metrics["create_time"] = pd.to_datetime(metrics["create_time"], utc=True)
    metrics = metrics.set_index("create_time").sort_index()
    keep = [c for c in ("sum_open_interest", "sum_taker_long_short_vol_ratio") if c in metrics]
    m = metrics[keep].resample("1h").last().reindex(frame.index)
    frame = frame.join(m)
    frame["oi"] = pd.to_numeric(frame.get("sum_open_interest"), errors="coerce")
    frame["taker"] = pd.to_numeric(frame.get("sum_taker_long_short_vol_ratio"), errors="coerce")
    frame["oi_ret6"] = frame["oi"].pct_change(6)
    frame["range"] = frame["high"] - frame["low"]
    frame["close_loc"] = (frame["close"] - frame["low"]) / frame["range"].replace(0.0, np.nan)
    frame["ema24"] = frame["close"].ewm(span=24, adjust=False, min_periods=24).mean()
    frame["ema96"] = frame["close"].ewm(span=96, adjust=False, min_periods=96).mean()
    frame["ret24"] = frame["close"].pct_change(24)
    frame["high20"] = frame["high"].rolling(20, min_periods=20).max().shift(1)
    frame["low20"] = frame["low"].rolling(20, min_periods=20).min().shift(1)
    frame["high48"] = frame["high"].rolling(48, min_periods=48).max().shift(1)
    frame["low48"] = frame["low"].rolling(48, min_periods=48).min().shift(1)
    frame["range_pos48"] = (frame["close"] - frame["low48"]) / (frame["high48"] - frame["low48"]).replace(0.0, np.nan)
    frame["range_expansion"] = frame["range"] / frame["range"].rolling(20, min_periods=10).mean()
    frame["rvol20"] = frame["volume"] / frame["volume"].rolling(20, min_periods=10).mean()
    frame["atr_pct"] = frame["range"].rolling(14, min_periods=14).mean() / frame["close"]
    frame["atr_rank"] = frame["atr_pct"].rolling(240, min_periods=120).rank(pct=True)
    return frame


def _signals(f: pd.DataFrame) -> dict[str, pd.Series]:
    flow = f["taker"] <= 0.98
    oi_neutral = f["oi_ret6"] <= 0.01
    return {
        "downside_break_acceptance": (f["close"] < f["low20"]) & (f["close_loc"] <= 0.45) & (f["range_expansion"] >= 1.05) & flow & oi_neutral,
        "failed_upper_reclaim": (f["high"] > f["high48"]) & (f["close"] < f["high48"]) & (f["close_loc"] <= 0.45) & flow & (f["ret24"] <= 0),
        "ema_retest_rejection": (f["ema24"] < f["ema96"]) & (f["high"] >= f["ema24"]) & (f["close"] < f["ema24"]) & (f["close_loc"] <= 0.45) & flow & oi_neutral,
        "lowvol_downside_persistence": (f["range_pos48"] <= 0.40) & (f["ret24"] <= 0) & (f["close"] < f["ema24"]) & flow & (f["rvol20"] >= 0.90) & (f["atr_rank"] <= 0.65),
    }


def _events(f: pd.DataFrame, signal: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> list[int]:
    value = signal.fillna(False).astype(bool) & (f.index >= start) & (f.index <= end)
    pos = np.flatnonzero(value.to_numpy()); kept: list[int] = []; last = -(HORIZON + 1)
    for i in pos:
        if i + HORIZON < len(f) and i - last >= max(HORIZON + 1, COOLDOWN):
            kept.append(int(i)); last = int(i)
    return kept


def _values(f: pd.DataFrame, events: list[int]) -> np.ndarray:
    if not events:
        return np.asarray([], dtype=float)
    idx = np.asarray(events); entry = f["open"].iloc[idx + 1].to_numpy(dtype=float); close = f["close"].iloc[idx + HORIZON].to_numpy(dtype=float)
    valid = np.isfinite(entry) & (entry > 0) & np.isfinite(close)
    return ((entry[valid] - close[valid]) / entry[valid] * 10000.0) - COST_BPS


def _stats(v: np.ndarray) -> dict[str, float | int | None]:
    if not len(v):
        return {"trades": 0, "net_bps": None, "avg_bps": None, "pf": None, "win_rate": None}
    wins = float(v[v > 0].sum()); losses = float(-v[v < 0].sum())
    return {"trades": int(len(v)), "net_bps": float(v.sum()), "avg_bps": float(v.mean()), "pf": float(wins / losses) if losses else None, "win_rate": float((v > 0).mean())}


def run(scope_days: int = 730) -> dict[str, Any]:
    frames = {s: _load(s) for s in SYMBOLS}
    end = min(f.index.max() for f in frames.values()); start = end - pd.Timedelta(days=int(scope_days)); split = start + (end - start) * 0.70
    rows: list[dict[str, Any]] = []
    for family in _signals(frames[SYMBOLS[0]]):
        per_symbol: dict[str, Any] = {}; pooled: list[float] = []; train: list[float] = []; hold: list[float] = []
        for symbol, f in frames.items():
            ev = _events(f, _signals(f)[family], start, end); tr = [i for i in ev if f.index[i] < split]; ho = [i for i in ev if f.index[i] >= split]
            vals = _values(f, ev); tv = _values(f, tr); hv = _values(f, ho); pooled.extend(vals.tolist()); train.extend(tv.tolist()); hold.extend(hv.tolist())
            per_symbol[symbol] = {"full": _stats(vals), "train": _stats(tv), "holdout": _stats(hv)}
        full = _stats(np.asarray(pooled)); trn = _stats(np.asarray(train)); hld = _stats(np.asarray(hold)); symbol_nets = [x["full"]["net_bps"] for x in per_symbol.values() if x["full"]["net_bps"] is not None]
        rows.append({"family": family, "full": full, "train": trn, "holdout": hld, "per_symbol": per_symbol, "equal_weight_symbol_net_mean_bps": float(np.mean(symbol_nets)) if symbol_nets else None, "equal_weight_symbol_net_median_bps": float(np.median(symbol_nets)) if symbol_nets else None})
    rows.sort(key=lambda r: float(r["train"]["net_bps"] or -1e18), reverse=True)
    return {"schema_version": "short_70k_universe_expansion_screen_v1", "report": "SHORT_70K_UNIVERSE_EXPANSION_SCREEN", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "scope_end": end.isoformat(), "train_end": split.isoformat()}, "execution_contract": {"entry": "closed 1h signal N -> next 1h open", "exit": "fixed 48 bars", "cooldown_bars": COOLDOWN, "cost_bps": COST_BPS, "context": "OHLCV + 5m metrics resampled to 1h", "comparability": "exploratory wider universe; not the three-coin 70k ceiling"}, "target": {"net_return_bps": 70000.0, "meaning": "research target, not acceptance gate"}, "rows": rows, "report_hash": canonical_hash(rows)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--scope-days", type=int, default=730); p.add_argument("--save", default="analysis/reports/short_70k_universe_expansion_screen_1h_730d_20260831.json"); a = p.parse_args(); r = run(max(60, int(a.scope_days))); path = Path(a.save); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8"); print(f"Saved: {path} | rows={len(r['rows'])}");
    for row in r["rows"]: print(row["family"], row["full"]["trades"], round(float(row["full"]["net_bps"] or 0), 1), "avg", round(float(row["full"]["avg_bps"] or 0), 2), "train", round(float(row["train"]["net_bps"] or 0), 1), "hold", round(float(row["holdout"]["net_bps"] or 0), 1), "sym_mean", round(float(row["equal_weight_symbol_net_mean_bps"] or 0), 1), "sym_med", round(float(row["equal_weight_symbol_net_median_bps"] or 0), 1))


if __name__ == "__main__": main()
