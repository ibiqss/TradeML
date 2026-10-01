# -*- coding: utf-8 -*-
"""Predeclared context gates on the existing Transition LONG ranker.

This is a narrow causal repair test, not a new free-form sweep.  The
per-symbol score and quantile are fitted on the first 70% only; each context
gate is selected on that training segment and then reported on untouched
holdout/recent data.  No candidate or runtime configuration is written.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import BASE_FEATURES, _features  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "TRANSITION"
HORIZONS = (12, 24, 48, 96)
QUANTILES = (0.80, 0.90)
COST_BPS = 20.0


def stats(values: np.ndarray) -> dict[str, Any]:
    a = np.asarray(values, dtype=float); a = a[np.isfinite(a)]
    if not len(a): return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None, "max_dd_bps": 0.0, "win_rate": None}
    w, l = a[a > 0], a[a < 0]; e = np.cumsum(a); dd = np.maximum.accumulate(e) - e
    return {"trades": int(len(a)), "net_bps": float(a.sum()), "avg_bps": float(a.mean()), "pf": float(w.sum() / abs(l.sum())) if len(l) else None, "max_dd_bps": float(dd.max()), "win_rate": float((a > 0).mean())}


def target(frame: pd.DataFrame, horizon: int) -> pd.Series:
    entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1)
    close = pd.to_numeric(frame["close"], errors="coerce").shift(-int(horizon))
    return (close - entry) / entry * 10_000.0 - COST_BPS


def values(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int) -> tuple[np.ndarray, pd.DatetimeIndex]:
    out: list[float] = []; times: list[pd.Timestamp] = []
    for ts in events:
        p = int(frame.index.get_loc(ts))
        if p + int(horizon) >= len(frame): continue
        entry = float(frame["open"].iloc[p + 1]); close = float(frame["close"].iloc[p + int(horizon)])
        if np.isfinite(entry) and entry > 0 and np.isfinite(close): out.append((close - entry) / entry * 10_000.0 - COST_BPS); times.append(ts)
    return np.asarray(out, dtype=float), pd.DatetimeIndex(times, tz="UTC") if times else pd.DatetimeIndex([], tz="UTC")


def events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool) & (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, int(horizon)))


def model_scores(x: pd.DataFrame, y: pd.Series, mask: pd.Series) -> tuple[pd.Series, pd.Series]:
    train_index = x.index[mask & y.notna()]
    if len(train_index) < 80: raise ValueError("insufficient training rows")
    medians = x.loc[train_index].median().fillna(0.0)
    model = HistGradientBoostingRegressor(max_iter=180, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=8.0, random_state=20260902)
    model.fit(x.loc[train_index].fillna(medians).fillna(0.0), y.loc[train_index].to_numpy(dtype=float))
    return pd.Series(model.predict(x.fillna(medians).fillna(0.0)), index=x.index), x.loc[train_index].fillna(medians).fillna(0.0).index.to_series()


def gates() -> dict[str, Callable[[pd.DataFrame], pd.Series]]:
    return {
        "none": lambda f: pd.Series(True, index=f.index),
        "flow_nonnegative": lambda f: f["flow_delta"] >= 0.0,
        "peer_nonnegative": lambda f: f["peer_basket_return_24"] >= 0.0,
        "relative_nonnegative": lambda f: f["relative_strength_24"] >= 0.0,
        "oi_nonnegative": lambda f: f["oi_pct_6"] >= 0.0,
        "ema_aligned": lambda f: f["close"] > f["ema24"],
        "close_location_55": lambda f: f["close_location"] >= 0.55,
        "flow_peer": lambda f: (f["flow_delta"] >= 0.0) & (f["peer_basket_return_24"] >= 0.0),
        "flow_relative": lambda f: (f["flow_delta"] >= 0.0) & (f["relative_strength_24"] >= 0.0),
        "peer_relative": lambda f: (f["peer_basket_return_24"] >= 0.0) & (f["relative_strength_24"] >= 0.0),
        "sponsored_reclaim": lambda f: (f["flow_delta"] >= 0.0) & (f["taker_buy_ratio"] >= 0.50) & (f["oi_pct_6"] >= -0.01) & (f["peer_basket_return_24"] >= 0.0),
        "accepted_context": lambda f: (f["flow_delta"] >= 0.0) & (f["peer_basket_return_24"] >= 0.0) & (f["relative_strength_24"] >= 0.0) & (f["close"] > f["ema24"]) & (f["close_location"] >= 0.55),
    }


def run(scope_days: int = 730) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    end = min(pd.Timestamp(f.index.max()) for f in frames.values()); start = end - pd.Timedelta(days=int(scope_days)); split = start + (end - start) * 0.70
    rows: list[dict[str, Any]] = []
    value_cache: dict[tuple[int, float, str, str], tuple[np.ndarray, pd.DatetimeIndex]] = {}
    for symbol, frame in frames.items():
        regime_mask = frame.attrs["_contract_regime_table"]["regime_id"].reindex(frame.index).eq(REGIME).fillna(False)
        x = _features(frame)
        for horizon in HORIZONS:
            y = target(frame, horizon); train_mask = regime_mask & (frame.index >= start) & (frame.index < split) & y.notna()
            try: scores, _ = model_scores(x, y, train_mask)
            except ValueError: continue
            train_scores = scores.loc[train_mask]
            for quantile in QUANTILES:
                threshold = float(train_scores.quantile(float(quantile))); base = regime_mask & (scores >= threshold) & (frame.index >= start) & (frame.index < end)
                for name, gate_fn in gates().items():
                    gate = gate_fn(frame).fillna(False).astype(bool); signal = base & gate
                    selected = events(frame, signal, horizon, start, end); vals, times = values(frame, selected, horizon)
                    value_cache[(horizon, float(quantile), name, symbol)] = (vals, times)
                    tr, ho, recent = vals[times < split], vals[times >= split], vals[times >= end - pd.Timedelta(days=120)]
                    rows.append({"symbol": symbol, "horizon_bars": horizon, "quantile": quantile, "gate": name, "threshold": threshold, "full": stats(vals), "train": stats(tr), "holdout": stats(ho), "recent_120d": stats(recent), "stress": stats(vals - 40.0), "signal_count": int(signal.sum())})
    pooled: list[dict[str, Any]] = []
    for horizon in HORIZONS:
        for quantile in QUANTILES:
            for gate in gates():
                matching = [r for r in rows if r["horizon_bars"] == horizon and r["quantile"] == quantile and r["gate"] == gate]
                if not matching: continue
                # Keep actual pooled values so drawdown/PF are not inferred
                # from symbol aggregates.  Values were cached during the
                # model pass; never refit the model here.
                all_vals: list[float] = []; all_times: list[pd.Timestamp] = []
                for symbol in SYMBOLS:
                    v, t = value_cache.get((horizon, float(quantile), gate, symbol), (np.empty(0), pd.DatetimeIndex([], tz="UTC")))
                    all_vals.extend(v.tolist()); all_times.extend(t.tolist())
                order = sorted(range(len(all_times)), key=lambda i: all_times[i]) if all_times else []
                av = np.asarray([all_vals[i] for i in order], dtype=float) if order else np.empty(0)
                at = pd.DatetimeIndex([all_times[i] for i in order]) if order else pd.DatetimeIndex([], tz="UTC")
                pooled.append({"horizon_bars": horizon, "quantile": quantile, "gate": gate, "full": stats(av), "train": stats(av[at < split]), "holdout": stats(av[at >= split]), "recent_120d": stats(av[at >= end - pd.Timedelta(days=120)]), "stress": stats(av - 40.0), "per_symbol": matching})
    pooled.sort(key=lambda r: (float(r["train"]["net_bps"]), float(r["holdout"]["net_bps"])), reverse=True)
    return {"schema_version": "transition_long_ranker_context_gate_v1", "report": "TRANSITION_LONG_RANKER_CONTEXT_GATE", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side": "LONG", "regime": REGIME, "symbols": list(SYMBOLS), "scope": {"scope_days": scope_days, "start": start.isoformat(), "train_end": split.isoformat(), "end": end.isoformat()}, "policy": {"base": "per_symbol train-only HistGradientBoosting score quantile", "gates": list(gates()), "selection": "train-only", "cost_bps": COST_BPS}, "rows": rows, "pooled": pooled, "top_train": pooled[:50], "top_full": sorted(pooled, key=lambda r: r["full"]["net_bps"], reverse=True)[:50], "top_holdout": sorted(pooled, key=lambda r: r["holdout"]["net_bps"], reverse=True)[:50], "report_hash": canonical_hash(pooled)}


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--scope-days", type=int, default=730); p.add_argument("--save", default="analysis/reports/transition_long_ranker_context_gate_730d_20260902.json"); a = p.parse_args(); report = run(max(180, int(a.scope_days))); path = ROOT / a.save; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"); print(f"Saved: {path} rows={len(report['rows'])}");
    for r in report["top_train"][:30]: print(r["gate"], "h", r["horizon_bars"], "q", r["quantile"], "n", r["full"]["trades"], "full", round(r["full"]["net_bps"], 1), "train", round(r["train"]["net_bps"], 1), "hold", round(r["holdout"]["net_bps"], 1), "recent", round(r["recent_120d"]["net_bps"], 1), "stress", round(r["stress"]["net_bps"], 1))


if __name__ == "__main__": main()
