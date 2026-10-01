# -*- coding: utf-8 -*-
"""Causal rolling Transition LONG ranker screen.

Research-only.  A small, predeclared rolling model is refit on prior
Transition observations only; it cannot create a candidate or shadow bundle.
The purpose is to test whether the apparent full-sample 70k ranker edge
survives a regime change without leaking holdout information.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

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
HORIZONS = (12, 24, 48)
LOOKBACK_DAYS = (90, 180, 360)
QUANTILES = (0.80, 0.90)
# A 90-day refit is deliberate: it is frequent enough to react to the
# 2026 regime change but avoids fitting hundreds of near-identical models.
REFIT_DAYS = 90
COST_BPS = 20.0


def _stats(values: np.ndarray) -> dict[str, Any]:
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None, "max_dd_bps": 0.0, "win_rate": None}
    wins, losses = a[a > 0], a[a < 0]
    equity = np.cumsum(a)
    return {
        "trades": int(len(a)),
        "net_bps": float(a.sum()),
        "avg_bps": float(a.mean()),
        "pf": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
        "max_dd_bps": float((np.maximum.accumulate(equity) - equity).max()),
        "win_rate": float((a > 0).mean()),
    }


def _target(frame: pd.DataFrame, horizon: int) -> pd.Series:
    entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1)
    exit_price = pd.to_numeric(frame["close"], errors="coerce").shift(-int(horizon))
    return (exit_price - entry) / entry * 10_000.0 - COST_BPS


def _model(x_train: pd.DataFrame, y_train: pd.Series) -> tuple[HistGradientBoostingRegressor, pd.Series]:
    medians = x_train.median().fillna(0.0)
    model = HistGradientBoostingRegressor(
        max_iter=60,
        learning_rate=0.05,
        max_leaf_nodes=12,
        min_samples_leaf=24,
        l2_regularization=8.0,
        random_state=20260902,
    )
    model.fit(x_train.fillna(medians).fillna(0.0), y_train.to_numpy(dtype=float))
    return model, medians


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, int(horizon)))


def _values(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int) -> tuple[np.ndarray, pd.DatetimeIndex]:
    vals: list[float] = []
    times: list[pd.Timestamp] = []
    for timestamp in events:
        p = int(frame.index.get_loc(timestamp))
        if p + int(horizon) >= len(frame):
            continue
        entry = float(frame["open"].iloc[p + 1])
        close = float(frame["close"].iloc[p + int(horizon)])
        if np.isfinite(entry) and entry > 0 and np.isfinite(close):
            vals.append((close - entry) / entry * 10_000.0 - COST_BPS)
            times.append(timestamp)
    return np.asarray(vals, dtype=float), pd.DatetimeIndex(times, tz="UTC") if times else pd.DatetimeIndex([], tz="UTC")


def _rolling_signal(frame: pd.DataFrame, regime_mask: pd.Series, x: pd.DataFrame, y: pd.Series, *, start: pd.Timestamp, end: pd.Timestamp, horizon: int, lookback_days: int, quantile: float) -> pd.Series:
    signal = pd.Series(False, index=frame.index)
    refit = pd.date_range(start.normalize(), end.normalize(), freq=f"{REFIT_DAYS}D", tz="UTC")
    for as_of in refit:
        lower = as_of - pd.Timedelta(days=int(lookback_days))
        train_mask = regime_mask & (frame.index >= lower) & (frame.index < as_of) & y.notna()
        train_index = x.index[train_mask]
        if len(train_index) < 60:
            continue
        model, medians = _model(x.loc[train_index], y.loc[train_index])
        scores = pd.Series(model.predict(x.loc[train_index].fillna(medians).fillna(0.0)), index=train_index)
        threshold = float(scores.quantile(float(quantile)))
        until = min(as_of + pd.Timedelta(days=REFIT_DAYS), end)
        apply_mask = regime_mask & (frame.index >= as_of) & (frame.index < until)
        apply_index = x.index[apply_mask]
        if len(apply_index):
            apply_scores = model.predict(x.loc[apply_index].fillna(medians).fillna(0.0))
            signal.loc[apply_index] = apply_scores >= threshold
    return signal


def run(scope_days: int = 730) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: raw[s] for s in SYMBOLS}
    end = min(pd.Timestamp(f.index.max()) for f in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = start + (end - start) * 0.70
    rows: list[dict[str, Any]] = []
    for horizon in HORIZONS:
        for lookback in LOOKBACK_DAYS:
            for quantile in QUANTILES:
                pooled_vals: list[np.ndarray] = []
                pooled_times: list[pd.DatetimeIndex] = []
                by_symbol: dict[str, Any] = {}
                for symbol, frame in frames.items():
                    regime_mask = frame.attrs["_contract_regime_table"]["regime_id"].reindex(frame.index).eq(REGIME).fillna(False)
                    x = _features(frame)
                    y = _target(frame, horizon)
                    signal = _rolling_signal(frame, regime_mask, x, y, start=start, end=end, horizon=horizon, lookback_days=lookback, quantile=quantile)
                    events = _events(frame, signal, horizon, start, end)
                    values, times = _values(frame, events, horizon)
                    pooled_vals.append(values); pooled_times.append(times)
                    by_symbol[symbol] = {"full": _stats(values), "train": _stats(values[times < split]) if len(times) else _stats(values), "holdout": _stats(values[times >= split]) if len(times) else _stats(values), "recent_120d": _stats(values[times >= end - pd.Timedelta(days=120)]) if len(times) else _stats(values)}
                values = np.concatenate(pooled_vals) if pooled_vals else np.empty(0)
                times = pooled_times[0].append(pooled_times[1:]) if pooled_times else pd.DatetimeIndex([], tz="UTC")
                if len(times):
                    order = np.argsort(times.to_numpy()); values, times = values[order], times[order]
                train, hold, recent = values[times < split], values[times >= split], values[times >= end - pd.Timedelta(days=120)]
                rows.append({"horizon_bars": horizon, "lookback_days": lookback, "quantile": quantile, "full": _stats(values), "train": _stats(train), "holdout": _stats(hold), "recent_120d": _stats(recent), "stress": _stats(values - 40.0), "by_symbol": by_symbol})
    return {
        "schema_version": "transition_long_rolling_ranker_v1",
        "report": "TRANSITION_LONG_ROLLING_RANKER",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side": "LONG",
        "regime": REGIME,
        "symbols": list(SYMBOLS),
        "scope": {"scope_days": int(scope_days), "start": start.isoformat(), "train_end": split.isoformat(), "end": end.isoformat()},
        "policy": {"rolling_lookback_days": list(LOOKBACK_DAYS), "refit_days": REFIT_DAYS, "horizons": list(HORIZONS), "quantiles": list(QUANTILES), "features": list(BASE_FEATURES), "holdout_never_used": True},
        "rows": rows,
        "top_full": sorted(rows, key=lambda r: r["full"]["net_bps"], reverse=True),
        "top_holdout": sorted(rows, key=lambda r: r["holdout"]["net_bps"], reverse=True),
        "report_hash": canonical_hash(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--scope-days", type=int, default=730); parser.add_argument("--save", default="analysis/reports/transition_long_rolling_ranker_730d_20260902.json"); args = parser.parse_args()
    report = run(max(180, int(args.scope_days)))
    path = ROOT / args.save; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Saved: {path} rows={len(report['rows'])}")
    for row in report["top_full"]:
        print("h", row["horizon_bars"], "lb", row["lookback_days"], "q", row["quantile"], "n", row["full"]["trades"], "full", round(row["full"]["net_bps"], 1), "pf", row["full"]["pf"], "hold", round(row["holdout"]["net_bps"], 1), "recent", round(row["recent_120d"]["net_bps"], 1), "stress", round(row["stress"]["net_bps"], 1))


if __name__ == "__main__":
    main()
