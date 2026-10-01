# -*- coding: utf-8 -*-
"""Research-only 5m OI/taker sequence SHORT search.

The hypotheses describe a causal path (long inventory build, price
non-progression, then OI/flow rollover).  They are independent of the 1h
downside-impulse core and are scored on a closed 5m candle with next-open
entry.  No candidate or runtime state is written.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (288, 576, 1152)  # 24h, 48h, 96h
SCOPE_DAYS = 730
COST_BPS = 20.0
TARGET_BPS = 70_000.0


def _load(symbol: str) -> pd.DataFrame:
    # Keep the 5m discovery pass memory bounded.  The full OHLCV archive is
    # wide; only columns used by the pre-registered hypotheses are loaded.
    hist = pd.read_parquet(
        Path("data/historical") / f"{symbol}USDT_5m.parquet",
        columns=["timestamp", "open", "high", "low", "close", "quote_volume", "delta_ratio"],
    )
    hist["timestamp"] = pd.to_datetime(hist["timestamp"], unit="ms", utc=True)
    hist = hist.set_index("timestamp").sort_index()
    metrics = pd.read_parquet(
        Path("data/futures_context") / f"{symbol}USDT_metrics_5m.parquet",
        columns=["create_time", "sum_open_interest", "sum_taker_long_short_vol_ratio", "count_long_short_ratio", "count_toptrader_long_short_ratio"],
    )
    metrics["create_time"] = pd.to_datetime(metrics["create_time"], unit="ms", utc=True)
    metrics = metrics.set_index("create_time").sort_index()
    keep = [c for c in ("sum_open_interest", "sum_taker_long_short_vol_ratio", "count_long_short_ratio", "count_toptrader_long_short_ratio") if c in metrics.columns]
    f = hist.join(metrics[keep], how="left")
    f["oi"] = pd.to_numeric(f.get("sum_open_interest"), errors="coerce")
    f["taker"] = pd.to_numeric(f.get("sum_taker_long_short_vol_ratio"), errors="coerce")
    f["crowd"] = pd.to_numeric(f.get("count_long_short_ratio"), errors="coerce")
    f["top"] = pd.to_numeric(f.get("count_toptrader_long_short_ratio"), errors="coerce")
    f["oi_ret12"] = f["oi"].pct_change(12); f["oi_ret48"] = f["oi"].pct_change(48)
    f["ret3"] = f["close"].pct_change(3); f["ret12"] = f["close"].pct_change(12); f["ret48"] = f["close"].pct_change(48)
    f["ema48"] = f["close"].ewm(span=48, adjust=False, min_periods=48).mean()
    f["range"] = f["high"] - f["low"]; f["close_loc"] = (f["close"] - f["low"]) / f["range"].replace(0.0, np.nan)
    f["high288"] = f["high"].rolling(288, min_periods=144).max().shift(1)
    f["low288"] = f["low"].rolling(288, min_periods=144).min().shift(1)
    f["rvol48"] = f["quote_volume"] / f["quote_volume"].rolling(48, min_periods=24).mean()
    f["taker6_prev"] = f["taker"].shift(3).rolling(6, min_periods=3).mean()
    f["oi6_prev"] = f["oi_ret12"].shift(1).rolling(6, min_periods=3).mean()
    f["crowd6_prev"] = f["crowd"].shift(3).rolling(6, min_periods=3).mean()
    f["top6_prev"] = f["top"].shift(3).rolling(6, min_periods=3).mean()
    return f


def _state_entry(s: pd.Series, cooldown: int = 288) -> pd.Series:
    s = s.fillna(False).astype(bool); return s & ~s.shift(1).rolling(cooldown, min_periods=1).max().fillna(False).astype(bool)


def _families(f: pd.DataFrame) -> dict[str, pd.Series]:
    # Every condition is evaluated at the closed 5m signal candle.  Previous
    # rolling means intentionally exclude the current candle.
    return {
        "oi_price_long_build_rollover": _state_entry((f["oi6_prev"] >= 0.002) & (f["ret12"].shift(3) >= 0.002) & (f["oi_ret12"] <= -0.002) & (f["ret3"] <= 0.0) & (f["close"] < f["ema48"])),
        "oi_spike_no_progress": _state_entry((f["oi_ret12"] >= 0.005) & (f["ret12"].abs() <= 0.0015) & (f["taker"] >= 1.05) & (f["close_loc"] <= 0.45)),
        "taker_crowd_rollover": _state_entry((f["taker6_prev"] >= 1.05) & (f["taker"] <= 0.95) & (f["ret3"] <= 0.0) & (f["close"] < f["ema48"])),
        "top_trader_rollover": _state_entry((f["top6_prev"] >= 1.05) & (f["top"] < f["top"].shift(1)) & (f["ret3"] <= 0.0) & (f["close"] < f["ema48"])),
        "crowd_oi_breakdown": _state_entry((f["crowd6_prev"] >= 1.05) & (f["oi_ret12"] <= -0.002) & (f["close"] < f["low288"]) & (f["taker"] <= 0.98)),
        "upper_sweep_oi_rollover": _state_entry((f["high"] > f["high288"]) & (f["close"] < f["high288"]) & (f["oi_ret12"] <= -0.002) & (f["taker"] <= 0.98) & (f["close_loc"] <= 0.40)),
        "oi_build_downside_acceptance": _state_entry((f["close"] < f["low288"]) & (f["oi_ret12"] >= 0.005) & (f["taker"] <= 0.95) & (f["close_loc"] <= 0.40)),
        "oi_unwind_downside_acceptance": _state_entry((f["close"] < f["low288"]) & (f["oi_ret12"] <= -0.005) & (f["taker"] <= 0.95) & (f["close_loc"] <= 0.40)),
    }


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[int]:
    s = signal.reindex(frame.index).fillna(False).astype(bool); s &= frame.index >= start; s &= frame.index <= end
    return [int(frame.index.get_loc(ts)) for ts in non_overlapping_event_index(frame, s, horizon)]


def _values(frame: pd.DataFrame, indices: list[int], horizon: int) -> list[float]:
    out: list[float] = []
    for i in indices:
        if i + horizon >= len(frame): continue
        en = float(frame["open"].iloc[i + 1]); ex = float(frame["close"].iloc[i + horizon])
        if np.isfinite(en) and en > 0 and np.isfinite(ex): out.append((en - ex) / en * 10000.0 - COST_BPS)
    return out


def _stats(vals: list[float]) -> dict[str, float | int | None]:
    a = np.asarray(vals, dtype=float)
    if not len(a): return {"trades": 0, "net_bps": None, "pf": None, "avg_bps": None, "win_rate": None}
    w = float(a[a > 0].sum()); l = float(-a[a < 0].sum())
    return {"trades": int(len(a)), "net_bps": float(a.sum()), "pf": float(w / l) if l else None, "avg_bps": float(a.mean()), "win_rate": float((a > 0).mean())}


def run(scope_days: int = SCOPE_DAYS) -> dict[str, object]:
    frames = {s: _load(s) for s in SYMBOLS}; end = min(f.index.max() for f in frames.values()); start = end - pd.Timedelta(days=int(scope_days)); split = start + (end - start) * 0.70; rows: list[dict[str, object]] = []
    family_masks = {s: _families(f) for s, f in frames.items()}
    for name in family_masks[SYMBOLS[0]]:
        for horizon in HORIZONS:
            tr: list[float] = []; ho: list[float] = []; fu: list[float] = []; counts: dict[str, int] = {}
            for s, f in frames.items():
                sig = family_masks[s][name]; ev = _events(f, sig, horizon, start, end); counts[s] = len(ev); tri = [i for i in ev if f.index[i] < split]; hoi = [i for i in ev if f.index[i] >= split]; tr += _values(f, tri, horizon); ho += _values(f, hoi, horizon); fu += _values(f, ev, horizon)
            ts = _stats(tr); hs = _stats(ho); fs = _stats(fu); rows.append({"family": name, "horizon_5m": horizon, "counts": counts, "train": ts, "holdout": hs, "full": fs, "selection_score": float(ts["net_bps"] or -1e18) if int(ts["trades"] or 0) >= 20 else -1e18})
    rows.sort(key=lambda x: float(x["selection_score"]), reverse=True)
    return {"schema_version": "short_70k_5m_oi_sequence_search_v1", "report": "SHORT_70K_5M_OI_SEQUENCE_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"signal_timeframe": "5m", "scope_days": int(scope_days), "scope_start": start.isoformat(), "scope_end": end.isoformat(), "train_end": split.isoformat()}, "target": {"net_return_bps": TARGET_BPS, "meaning": "research target, not acceptance gate"}, "search_policy": {"horizons_5m": list(HORIZONS), "cost_bps": COST_BPS, "cooldown_bars": 288, "selection": "train-only net bps, pre-registered OI/taker sequences"}, "rows": rows, "report_hash": canonical_hash(rows)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--scope-days", type=int, default=SCOPE_DAYS); p.add_argument("--save", default="analysis/reports/short_70k_5m_oi_sequence_search_5m_730d_20260831.json"); a = p.parse_args(); r = run(scope_days=max(60, int(a.scope_days))); path = Path(a.save); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8"); print(f"Saved: {path} | rows={len(r['rows'])}"); [print(x['family'],x['horizon_5m'],x['full']['trades'],round(float(x['full']['net_bps'] or 0),1),'train',round(float(x['train']['net_bps'] or 0),1),'hold',round(float(x['holdout']['net_bps'] or 0),1)) for x in r['rows']]


if __name__ == "__main__": main()
