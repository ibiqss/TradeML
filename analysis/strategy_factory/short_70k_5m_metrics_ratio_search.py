# -*- coding: utf-8 -*-
"""SHORT discovery using 5m futures positioning ratios aggregated to 1h.

The existing 1h edge uses OI/funding/agg-trade flow.  This experiment adds a
separate context source that was not present in that core: Binance metrics
5m taker long/short, account long/short, and top-trader ratios.  Metrics are
aggregated within each closed 1h candle; entries remain next-open.  This is a
fast train/holdout screen only, not a promotion or shadow writer.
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
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (24, 48, 96)
COST_BPS = 20.0
TARGET_BPS = 70_000.0


def _metrics_1h(symbol: str) -> pd.DataFrame:
    path = Path("data/futures_context") / f"{symbol}USDT_metrics_5m.parquet"
    raw = pd.read_parquet(path)
    raw["create_time"] = pd.to_datetime(raw["create_time"], unit="ms", utc=True)
    raw = raw.set_index("create_time").sort_index()
    cols = [c for c in ("sum_open_interest", "sum_taker_long_short_vol_ratio", "count_long_short_ratio", "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio") if c in raw]
    value = raw[cols].resample("1h", label="left", closed="left").agg({c: ("last" if c == "sum_open_interest" else "mean") for c in cols})
    value["metric_oi_ret6"] = value.get("sum_open_interest", pd.Series(index=value.index, dtype=float)).pct_change(6)
    for name, source in (("taker", "sum_taker_long_short_vol_ratio"), ("crowd", "count_long_short_ratio"), ("top", "count_toptrader_long_short_ratio")):
        series = pd.to_numeric(value.get(source, pd.Series(index=value.index, dtype=float)), errors="coerce")
        value[f"{name}_mean6"] = series.rolling(6, min_periods=3).mean()
        value[f"{name}_mean24"] = series.rolling(24, min_periods=12).mean()
        value[f"{name}_max12"] = series.rolling(12, min_periods=6).max()
        value[f"{name}_change3"] = series.diff(3)
    return value


def _prepare(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for symbol, frame in frames.items():
        f = frame.copy().join(_metrics_1h(symbol), how="left")
        f["range_expansion"] = f["range"] / f["range20_mean"].replace(0.0, np.nan)
        f["ret3"] = f["close"].pct_change(3)
        f["ret6"] = f["close"].pct_change(6)
        f["ret12"] = f["close"].pct_change(12)
        f["upper_wick"] = (f["high"] - f[["open", "close"]].max(axis=1)) / f["open"]
        f["lower_wick"] = (f[["open", "close"]].min(axis=1) - f["low"]) / f["open"]
        f["high24_prev"] = f["high"].rolling(24, min_periods=12).max().shift(1)
        f["low24_prev"] = f["low"].rolling(24, min_periods=12).min().shift(1)
        f.attrs["_contract_regime_table"] = frame.attrs.get("_contract_regime_table")
        f.attrs["oi_source"] = frame.attrs.get("oi_source", "unknown")
        out[symbol] = f
    return out


def _regime(f: pd.DataFrame, regime: str) -> pd.Series:
    if regime == "ALL_CONTEXT":
        return pd.Series(True, index=f.index)
    table = f.attrs.get("_contract_regime_table")
    return table["regime_id"].reindex(f.index).eq(regime).fillna(False) if isinstance(table, pd.DataFrame) else pd.Series(False, index=f.index)


def _families() -> dict[str, Any]:
    # Positioning thresholds are broad, pre-registered and intentionally not
    # fitted to the output of this run.
    return {
        "core_seller_taker_confirmation": ("SIDEWAYS_LOWVOL", lambda f: _regime(f, "SIDEWAYS_LOWVOL") & (f["range_position48"] <= 0.40) & (f["return24"] <= 0.0) & (f["close"] < f["ema24"]) & (f["flow_delta"] <= -0.05) & (f["rvol20"] >= 1.20) & (f["compression_ratio96"] <= 1.0) & (f["taker_mean6"] <= 0.90) & (f["taker_change3"] <= 0.0)),
        "core_crowded_long_rollover": ("SIDEWAYS_LOWVOL", lambda f: _regime(f, "SIDEWAYS_LOWVOL") & (f["range_position48"] <= 0.40) & (f["return24"] <= 0.0) & (f["close"] < f["ema24"]) & (f["flow_delta"] <= -0.05) & (f["rvol20"] >= 1.20) & (f["crowd_mean24"] >= 1.50) & (f["crowd_change3"] <= -0.05) & (f["taker_change3"] <= 0.0)),
        "core_top_trader_long_failure": ("SIDEWAYS_LOWVOL", lambda f: _regime(f, "SIDEWAYS_LOWVOL") & (f["range_position48"] <= 0.40) & (f["close"] < f["ema24"]) & (f["return24"] <= 0.0) & (f["flow_delta"] <= -0.05) & (f["top_mean24"] >= 1.20) & (f["top_change3"] <= 0.0)),
        "upper_break_taker_buy_rollover": ("ALL_CONTEXT", lambda f: _regime(f, "ALL_CONTEXT") & (f["high"] > f["high24_prev"]) & (f["close"] < f["high24_prev"]) & (f["close_location"] <= 0.45) & (f["taker_mean6"] >= 1.10) & (f["taker_change3"] <= -0.10)),
        "upper_break_crowded_long": ("ALL_CONTEXT", lambda f: _regime(f, "ALL_CONTEXT") & (f["high"] > f["high24_prev"]) & (f["close"] < f["high24_prev"]) & (f["crowd_mean24"] >= 1.50) & (f["top_mean24"] >= 1.20) & (f["flow_delta"] <= 0.0)),
        "breakdown_oi_build_taker_sell": ("ALL_CONTEXT", lambda f: _regime(f, "ALL_CONTEXT") & (f["close"] < f["low24_prev"]) & (f["close_location"] <= 0.45) & (f["metric_oi_ret6"] >= 0.003) & (f["taker_mean6"] <= 0.85) & (f["range_expansion"] >= 1.0)),
        "breakdown_oi_unwind_taker_sell": ("ALL_CONTEXT", lambda f: _regime(f, "ALL_CONTEXT") & (f["close"] < f["low24_prev"]) & (f["close_location"] <= 0.45) & (f["metric_oi_ret6"] <= -0.003) & (f["taker_mean6"] <= 0.85) & (f["flow_delta"] <= 0.0)),
        "long_short_crowd_price_rollover": ("ALL_CONTEXT", lambda f: _regime(f, "ALL_CONTEXT") & (f["crowd_mean24"] >= 1.75) & (f["taker_mean24"] >= 1.05) & (f["ret6"] <= 0.0) & (f["close"] < f["ema24"]) & (f["flow_delta"] <= 0.0)),
        "high_participation_top_trader_rejection": ("ALL_CONTEXT", lambda f: _regime(f, "ALL_CONTEXT") & (f["rvol20"] >= 1.5) & (f["top_max12"] >= 1.50) & (f["top_change3"] <= -0.05) & (f["close_location"] <= 0.40) & (f["ret3"] <= 0.0)),
    }


def _events(f: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[int]:
    value = signal.reindex(f.index).fillna(False).astype(bool); value &= f.index >= start; value &= f.index <= end
    return [int(f.index.get_loc(ts)) for ts in non_overlapping_event_index(f, value, horizon)]


def _returns(f: pd.DataFrame, events: list[int], horizon: int) -> np.ndarray:
    values = []
    for i in events:
        if i + horizon >= len(f):
            continue
        entry = float(f["open"].iloc[i + 1]); close = float(f["close"].iloc[i + horizon])
        if np.isfinite(entry) and entry > 0 and np.isfinite(close): values.append((entry - close) / entry * 10000.0 - COST_BPS)
    return np.asarray(values, dtype=float)


def _stats(v: np.ndarray) -> dict[str, Any]:
    if not len(v): return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None, "avg_bps": None}
    win = float(v[v > 0].sum()); loss = float(-v[v < 0].sum())
    return {"trades": int(len(v)), "net_bps": float(v.sum()), "pf": float(win / loss) if loss else None, "win_rate": float((v > 0).mean()), "avg_bps": float(v.mean())}


def run(*, scope_days: int = 730, top_n: int = 50) -> dict[str, Any]:
    frames = _prepare(_load_frames(list(SYMBOLS), "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True))
    end = min(f.index.max() for f in frames.values()); start = end - pd.Timedelta(days=int(scope_days)); split = start + (end - start) * 0.70
    rows = []
    for family, (regime, fn) in _families().items():
        for horizon in HORIZONS:
            train: list[float] = []; hold: list[float] = []; full: list[float] = []; counts = {}
            for symbol, f in frames.items():
                ev = _events(f, fn(f), horizon, start, end); counts[symbol] = len(ev); tr = [i for i in ev if f.index[i] < split]; ho = [i for i in ev if f.index[i] >= split]
                full.extend(_returns(f, ev, horizon)); train.extend(_returns(f, tr, horizon)); hold.extend(_returns(f, ho, horizon))
            tr_s = _stats(np.asarray(train)); ho_s = _stats(np.asarray(hold)); fu_s = _stats(np.asarray(full))
            rows.append({"family": family, "regime": regime, "horizon_bars": horizon, "counts": counts, "train": tr_s, "holdout": ho_s, "full": fu_s, "selection_score": float(tr_s["net_bps"] or -1e18) if int(tr_s["trades"] or 0) >= 20 else -1e18})
    rows.sort(key=lambda r: float(r["selection_score"]), reverse=True)
    return {"schema_version": "short_70k_5m_metrics_ratio_search_v1", "report": "SHORT_70K_5M_METRICS_RATIO_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h_signal_5m_metrics", "scope_days": scope_days, "scope_start": start.isoformat(), "scope_end": end.isoformat(), "train_end": split.isoformat()}, "target": {"net_return_bps": TARGET_BPS, "meaning": "research target, not acceptance gate"}, "data_sources": {"ohlcv": "data/historical/*_1h.parquet", "metrics_5m": "data/futures_context/*_metrics_5m.parquet"}, "search_policy": {"families": list(_families()), "horizons": list(HORIZONS), "selection": "train-only net bps, next-open entry", "cost_bps": COST_BPS}, "coarse_count": len(rows), "rows": rows[: max(1, int(top_n))], "all_rows": rows, "report_hash": canonical_hash({"rows": rows, "scope": [start.isoformat(), end.isoformat()]})}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--scope-days", type=int, default=730); p.add_argument("--top-n", type=int, default=50); p.add_argument("--save", default="analysis/reports/short_70k_5m_metrics_ratio_search_1h_730d_20260831.json"); a = p.parse_args(); r = run(scope_days=max(60, int(a.scope_days)), top_n=max(1, int(a.top_n))); path = Path(a.save); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(r, ensure_ascii=False, indent=2, default=str), encoding="utf-8"); print(f"Saved: {path} | rows={len(r['all_rows'])}"); [print(x['family'], x['horizon_bars'], x['full'].get('trades'), round(float(x['full'].get('net_bps') or 0.0), 1), 'train', round(float(x['train'].get('net_bps') or 0.0), 1), 'hold', round(float(x['holdout'].get('net_bps') or 0.0), 1)) for x in r['rows']]


if __name__ == "__main__": main()
