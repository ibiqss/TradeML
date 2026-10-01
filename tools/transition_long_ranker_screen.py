# -*- coding: utf-8 -*-
"""Train-only causal ranker screen for the TRANSITION LONG slot.

Exploratory only: the model is fit on the first 70% of the 730-day window,
quantiles are chosen on that segment, and all windows are reported.  No
candidate, shadow bundle, registry, or live configuration is written.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import BASE_FEATURES, _features  # noqa: E402
from analysis.strategy_factory.research_experiment import save_report  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "TRANSITION"
HORIZONS = (12, 24, 48, 72, 96, 144)
QUANTILES = (0.50, 0.60, 0.70, 0.80, 0.90)
COST_BPS = 20.0


def stats(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"trades": 0, "net_bps": 0.0, "pf": None, "avg_bps": None}
    winners = a[a > 0]
    losers = a[a < 0]
    return {
        "trades": int(len(a)),
        "net_bps": float(a.sum()),
        "pf": float(winners.sum() / abs(losers.sum())) if len(losers) else None,
        "avg_bps": float(a.mean()),
        "win_rate": float((a > 0).mean()),
        "gross_winner_bps": float(winners.sum()) if len(winners) else 0.0,
        "gross_loser_bps": float(losers.sum()) if len(losers) else 0.0,
    }


def target(frame: pd.DataFrame, horizon: int) -> pd.Series:
    entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1)
    exit_price = pd.to_numeric(frame["close"], errors="coerce").shift(-int(horizon))
    return (exit_price - entry) / entry * 10_000.0 - COST_BPS


def event_values(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int) -> list[float]:
    values = []
    for timestamp in events:
        position = int(frame.index.get_loc(timestamp))
        if position + int(horizon) >= len(frame):
            continue
        entry = float(frame["open"].iloc[position + 1])
        exit_price = float(frame["close"].iloc[position + int(horizon)])
        if np.isfinite(entry) and entry > 0 and np.isfinite(exit_price):
            values.append((exit_price - entry) / entry * 10_000.0 - COST_BPS)
    return values


def events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, int(horizon)))


def run(scope_days: int, save_path: str | Path) -> dict:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = start + (end - start) * 0.70
    rows = []
    model_meta = []
    for symbol, frame in frames.items():
        regime_mask = frame.attrs["_contract_regime_table"]["regime_id"].reindex(frame.index).eq(REGIME).fillna(False)
        x = _features(frame)
        for horizon in HORIZONS:
            y = target(frame, horizon)
            train_mask = regime_mask & (frame.index >= start) & (frame.index < split) & y.notna()
            train_index = x.index[train_mask]
            if len(train_index) < 80:
                continue
            medians = x.loc[train_index].median().fillna(0.0)
            model = HistGradientBoostingRegressor(
                max_iter=180,
                learning_rate=0.05,
                max_leaf_nodes=15,
                min_samples_leaf=30,
                l2_regularization=8.0,
                random_state=20260902,
            )
            model.fit(x.loc[train_index].fillna(medians).fillna(0.0), y.loc[train_index].to_numpy(dtype=float))
            scores = pd.Series(model.predict(x.fillna(medians).fillna(0.0)), index=x.index)
            train_scores = scores.loc[train_mask]
            for quantile in QUANTILES:
                threshold = float(train_scores.quantile(quantile))
                signal = regime_mask & (scores >= threshold)
                selected = events(frame, signal, horizon, start, end)
                train_events = [item for item in selected if item < split]
                holdout_events = [item for item in selected if item >= split]
                rows.append({
                    "symbol": symbol,
                    "horizon_bars": int(horizon),
                    "quantile": float(quantile),
                    "threshold": threshold,
                    "train": stats(event_values(frame, train_events, horizon)),
                    "holdout": stats(event_values(frame, holdout_events, horizon)),
                    "full": stats(event_values(frame, selected, horizon)),
                })
            model_meta.append({"symbol": symbol, "horizon_bars": int(horizon), "train_rows": int(len(train_index)), "feature_count": int(x.shape[1])})

    pooled = []
    for horizon in HORIZONS:
        for quantile in QUANTILES:
            matching = [item for item in rows if item["horizon_bars"] == horizon and item["quantile"] == quantile]
            if not matching:
                continue
            pooled.append({
                "horizon_bars": int(horizon),
                "quantile": float(quantile),
                "symbols": [item["symbol"] for item in matching],
                "train": _merge_stats([row["train"] for row in matching]),
                "holdout": _merge_stats([row["holdout"] for row in matching]),
                "full": _merge_stats([row["full"] for row in matching]),
                "per_symbol": matching,
            })
    pooled.sort(key=lambda item: float(item["holdout"].get("net_bps") or -1e99), reverse=True)
    report = {
        "schema_version": "transition_long_train_only_ranker_screen_v1",
        "report": "TRANSITION_LONG_TRAIN_ONLY_RANKER_SCREEN",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side": "LONG",
        "regime": REGIME,
        "symbols": list(SYMBOLS),
        "scope": {"scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "recent_days": 120, "holdout_days": int(round(scope_days * 0.30))},
        "selection": "model fit and quantile threshold on train segment per symbol/horizon; holdout not used for selection",
        "features": list(BASE_FEATURES) + ["close_ema24_gap", "ema24_ema96_gap", "range_ratio"],
        "horizons": list(HORIZONS),
        "quantiles": list(QUANTILES),
        "models": model_meta,
        "per_symbol": rows,
        "pooled": pooled,
    }
    Path(save_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _merge_stats(items: list[dict]) -> dict:
    trades = sum(int(item.get("trades") or 0) for item in items)
    net = sum(float(item.get("net_bps") or 0.0) for item in items)
    win = sum(float(item.get("gross_winner_bps") or 0.0) for item in items)
    loss = sum(float(item.get("gross_loser_bps") or 0.0) for item in items)
    return {"trades": trades, "net_bps": net, "pf": (win / abs(loss)) if loss < 0 else None, "avg_bps": (net / trades) if trades else None, "win_rate": sum(float(item.get("win_rate") or 0.0) * int(item.get("trades") or 0) for item in items) / trades if trades else None, "gross_winner_bps": win, "gross_loser_bps": loss}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/transition_long_ranker_screen_730d_20260902.json")
    args = parser.parse_args()
    report = run(max(180, int(args.scope_days)), args.save)
    for item in report["pooled"][:15]:
        print(item["horizon_bars"], item["quantile"], item["full"], "holdout=", item["holdout"])


if __name__ == "__main__":
    main()
