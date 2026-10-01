# -*- coding: utf-8 -*-
"""Profile causal TRANSITION LONG feature rules before mechanism selection.

This is an exploratory diagnostic.  It uses fixed, economically named
thresholds, non-overlapping 1h events and a train/holdout split.  It does not
write a strategy or shadow bundle.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.research_experiment import _non_overlapping_signal_indices, _signal_indices

SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (48, 96)
REGIME = "TRANSITION"


def _rule_catalog(frame: pd.DataFrame) -> dict[str, pd.Series]:
    ema_gap = frame["ema24"] / frame["ema96"] - 1.0
    catalog: dict[str, pd.Series] = {}
    specs = {
        "ret24": (frame["return24"], (-0.01, 0.0, 0.005, 0.01)),
        "flow": (frame["flow_delta"], (-0.02, 0.0, 0.01, 0.02)),
        "oi6": (frame["oi_pct_6"], (-0.01, 0.0, 0.01)),
        "oi24": (frame["oi_pct_24"], (-0.02, 0.0, 0.01)),
        "funding_z": (frame["funding_z_48"], (-1.0, -0.5, 0.0, 0.5, 1.0)),
        "ema_gap": (ema_gap, (-0.01, 0.0, 0.005, 0.01)),
        "close_loc": (frame["close_location"], (0.45, 0.55, 0.65, 0.75)),
        "range_pos48": (frame["range_position48"], (0.5, 0.6, 0.7, 0.8)),
        "peer24": (frame["peer_basket_return_24"], (-0.01, 0.0, 0.005, 0.01)),
        "relative24": (frame["relative_strength_24"], (-0.01, 0.0, 0.005, 0.01)),
        "rvol20": (frame["rvol20"], (0.8, 1.0, 1.2, 1.5, 2.0)),
        "shock": (frame["shock_ratio"], (1.0, 1.2, 1.5, 2.0)),
        "compression": (frame["compression_ratio96"], (0.8, 1.0, 1.2, 1.5)),
        "atr_rank": (frame["atr_rank_240"], (0.4, 0.6, 0.7, 0.8)),
    }
    for name, (series, thresholds) in specs.items():
        for threshold in thresholds:
            catalog[f"{name}_ge_{threshold:g}"] = series >= threshold
            catalog[f"{name}_le_{threshold:g}"] = series <= threshold
    # Causal structure states; all levels are previous-window levels.
    catalog["above_high48"] = frame["close"] > frame["high48_prev"]
    catalog["above_high96"] = frame["close"] > frame["high96_prev"]
    catalog["below_ema24"] = frame["close"] <= frame["ema24"]
    catalog["ema12_above_ema24"] = frame["ema12"] > frame["ema24"]
    catalog["sweep_low48_reclaim"] = (frame["low"] < frame["low48_prev"]) & (frame["close"] > frame["low48_prev"])
    catalog["sweep_low96_reclaim"] = (frame["low"] < frame["low96_prev"]) & (frame["close"] > frame["low96_prev"])
    catalog["transition_onset"] = frame.attrs.get("_transition_onset", pd.Series(False, index=frame.index))
    return catalog


def _onset(table: pd.DataFrame) -> pd.Series:
    current = table["regime_id"].eq(REGIME)
    return current & table["regime_id"].shift(1).eq("SIDEWAYS_LOWVOL")


def _stats(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"trade_count": 0, "net_return_bps": 0.0, "gross_return_bps": 0.0, "pf": None, "max_dd_bps": 0.0}
    wins = values[values > 0]; losses = values[values < 0]
    equity = np.cumsum(values); dd = np.maximum.accumulate(equity) - equity
    return {"trade_count": int(len(values)), "net_return_bps": float(values.sum()), "gross_return_bps": float(values.sum() + 20.0 * len(values)), "pf": float(wins.sum() / abs(losses.sum())) if len(losses) else None, "max_dd_bps": float(dd.max())}


def _values(frame: pd.DataFrame, positions: list[int] | np.ndarray, horizon: int) -> np.ndarray:
    p = np.asarray(positions, dtype=int)
    p = p[(p + 1 < len(frame)) & (p + int(horizon) < len(frame))]
    if not len(p): return np.empty(0, dtype=float)
    op = frame["open"].to_numpy(dtype=float)[p + 1]
    cp = frame["close"].to_numpy(dtype=float)[p + int(horizon)]
    return ((cp - op) / op * 10000.0 - 20.0).astype(float)


def _summary(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp, split: pd.Timestamp) -> dict[str, Any]:
    table = frame.attrs["_contract_regime_table"]
    sig = signal.fillna(False).astype(bool) & frame.index.to_series().between(start, end)
    raw = _signal_indices(frame, sig, table["regime_id"].eq(REGIME), timeframe="1h")
    pos = _non_overlapping_signal_indices(frame, raw, horizon_bars=horizon)
    values = _values(frame, pos, horizon)
    times = frame.index[np.asarray(pos, dtype=int)[:len(values)]] if len(values) else pd.DatetimeIndex([], tz="UTC")
    train = values[times < split] if len(values) else values
    hold = values[times >= split] if len(values) else values
    return {"full": _stats(values), "train": _stats(train), "holdout": _stats(hold), "raw_signals": len(raw), "eligible": len(pos)}


def run(scope_days: int = 730) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    end = min(pd.Timestamp(f.index.max()) for f in frames.values())
    start = end - pd.Timedelta(days=scope_days)
    split = end - pd.Timedelta(days=round(scope_days * 0.30))
    rules: list[dict[str, Any]] = []
    catalogs: dict[str, dict[str, pd.Series]] = {}
    for symbol, frame in frames.items():
        frame.attrs["_transition_onset"] = _onset(frame.attrs["_contract_regime_table"])
        catalogs[symbol] = _rule_catalog(frame)
        for name, signal in catalogs[symbol].items():
            for horizon in HORIZONS:
                item = _summary(frame, signal, horizon, start, end, split)
                full = item["full"]; train = item["train"]; hold = item["holdout"]
                if int(train.get("trade_count") or 0) < 10 or int(hold.get("trade_count") or 0) < 3:
                    continue
                rules.append({"symbol": symbol, "rule": name, "horizon_bars": horizon, **item, "score": float(train.get("net_return_bps") or -1e18) + float(hold.get("net_return_bps") or -1e18)})
    # pooled view is useful for finding an invariant rule.  Re-run each rule
    # on all symbols and preserve per-symbol stats for concentration checks.
    pooled: list[dict[str, Any]] = []
    names = sorted({(x["rule"], x["horizon_bars"]) for x in rules})
    for name, horizon in names:
        blocks = [x for x in rules if x["rule"] == name and x["horizon_bars"] == horizon]
        if len(blocks) != len(SYMBOLS):
            continue
        all_rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            frame.attrs["_transition_onset"] = _onset(frame.attrs["_contract_regime_table"])
            item = _summary(frame, catalogs[symbol][name], horizon, start, end, split)
            table = frame.attrs["_contract_regime_table"]
            sig = catalogs[symbol][name].fillna(False).astype(bool) & frame.index.to_series().between(start, end)
            raw = _signal_indices(frame, sig, table["regime_id"].eq(REGIME), timeframe="1h")
            pos = _non_overlapping_signal_indices(frame, raw, horizon_bars=horizon)
            values = _values(frame, pos, horizon)
            times = frame.index[np.asarray(pos, dtype=int)[:len(values)]] if len(values) else pd.DatetimeIndex([], tz="UTC")
            for value, timestamp in zip(values, times):
                all_rows.append({"symbol": symbol, "signal_time": timestamp.isoformat(), "net_return_bps": float(value), "gross_return_bps": float(value + 20.0)})
        train = [r for r in all_rows if pd.Timestamp(r["signal_time"]) < split]
        hold = [r for r in all_rows if pd.Timestamp(r["signal_time"]) >= split]
        pooled.append({"rule": name, "horizon_bars": horizon, "full": _stats(np.asarray([r["net_return_bps"] for r in all_rows])), "train": _stats(np.asarray([r["net_return_bps"] for r in train])), "holdout": _stats(np.asarray([r["net_return_bps"] for r in hold])), "by_symbol": {b["symbol"]: {"full": b["full"], "train": b["train"], "holdout": b["holdout"]} for b in blocks}, "score": float(sum(float(r.get("net_return_bps") or 0) for r in train)) + float(sum(float(r.get("net_return_bps") or 0) for r in hold))})
    pooled.sort(key=lambda x: x["score"], reverse=True)
    return {"schema_version": "transition_long_feature_profiler_v1", "report": "TRANSITION_LONG_FEATURE_PROFILER", "research_only": True, "scope": {"scope_days": scope_days, "start": start.isoformat(), "split": split.isoformat(), "end": end.isoformat(), "regime": REGIME}, "pooled_top": pooled[:100], "symbol_rows": sorted(rules, key=lambda x: x["score"], reverse=True)[:500], "report_hash": canonical_hash({"scope": str(start), "pooled": pooled})}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--scope-days", type=int, default=730); parser.add_argument("--save", default="analysis/reports/transition_long_feature_profiler_730d_20260902.json"); args = parser.parse_args()
    report = run(max(180, int(args.scope_days))); path = Path(args.save); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"); print(f"Saved: {path} pooled={len(report['pooled_top'])}");
    for row in report["pooled_top"][:30]:
        print(row["rule"], row["horizon_bars"], row["full"].get("trade_count"), round(float(row["full"].get("net_return_bps") or 0), 1), round(float(row["train"].get("net_return_bps") or 0), 1), round(float(row["holdout"].get("net_return_bps") or 0), 1))
